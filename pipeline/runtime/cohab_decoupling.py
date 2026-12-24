"""
Slot 2 × Slot 3 Decoupled Cohabitation Primitives (`#044` + `#050 v2`)
(`pipeline/runtime/cohab_decoupling.py`).

100% aligned with upstream `invoker/orrery/slot2_slot3_cohab.py`, supporting both:
  - **Mode A (Shared-Layer Orthogonalized Cohabitation)**: `orthogonalize_slot2_bank_against_slot3`
    projects Slot 2 `u_stance` (and optionally `v_neg`) on shared layers (`L20/L22`) strictly
    orthogonal to Slot 3's subspace (`max_cos_after < 1e-8`), preserving `P_T`, `tau`, `sat`,
    `router_mode`, `router_ema_rho`, paired with `scale_value_tree_bank_doses(res_scale=0.75)`.
  - **Mode B (Hard Layer-Separated Hot-Plug)**: asserts zero shared layers between Slot 2
    (e.g. `L15/18`) and Slot 3 (e.g. `L20/22/24`).
  - **Multi-Slot Hook Composition (`compose_decoupled_multi_slot_hooks`)**: native `NumPy`,
    `PyTorch`, and `MLX` execution with fixed `("slot2", "style", "slot3")` order (preserving
    `style_before_attitude`), per-position joint L2 norm cap (`0.18` steady / `0.28` Token-0 &
    lead window), optional `parallel_clean_readout` and `dynamic_ortho_mode`, and exact zero
    preservation on untouched/spliced positions (`spliced_delta == 0.0`).
"""

from __future__ import annotations

import copy
import inspect
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pipeline.runtime.slot2_cognition import (
    Slot2CognitionBank,
    orthonormalize_columns,
    project_out_orthonormal,
    unit_vector_f64,
)
from pipeline.runtime.slot3_attitude import MultiLayerValueTreeBank

LEGAL_COHAB_MODES: Tuple[str, ...] = ("mode_a", "mode_b")
LEGAL_SLOT_NAMES: Tuple[str, ...] = ("slot2", "style", "slot3")


def _is_mlx_array(x: Any) -> bool:
    return type(x).__module__.startswith("mlx.")


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def extract_slot3_layer_basis(
    vt_bank: MultiLayerValueTreeBank,
    layer: int,
    *,
    include_tap_a: bool = True,
) -> np.ndarray:
    """
    Collect and orthonormalize (in `float64`) all Slot 3 directions present at `layer`:
      - `U_bank_probe_by_layer[layer]` & `shell_basis_probe_by_layer[layer]` (if probe layer)
      - All clusters' `V_steer.T` and `V_suppress.T` (if steer layer)
      - `lead_anti_spec.V_anti_by_layer[layer].T` (if present)
      - `tap_a_spec` secular drift & cluster prototypes (when `include_tap_a=True`).

    Returns `[d_model, r]` float64 orthonormal matrix (`r == 0` if `layer` is unused by Slot 3).
    """
    if not isinstance(vt_bank, MultiLayerValueTreeBank):
        raise TypeError(f"Expected MultiLayerValueTreeBank, got {type(vt_bank).__name__}.")
    l_int = int(layer)
    d = vt_bank.d_model
    cols: List[np.ndarray] = []

    if l_int in vt_bank.probe_layers:
        # [BUG FIX - Full-D Slot 3 Prototype Basis Extraction in Mode-A Orthogonalization]:
        # (1) Problem Fixed: In `probe_space="full_d"`, `U_bank_probe_by_layer[l]` is either
        #     empty `(0, 0)` (missing the full-D cluster prototypes) or `(D, D)` (which would
        #     span all of R^D and collapse Slot 2 `u_stance` to zero).
        # (2) Resolution Logic: When `vt_bank.is_full_d_probe_layer(l_int)` is True, collect
        #     each cluster's full-D prototypes `[P_c, D].T` instead of `U_bank`; otherwise use
        #     the low-rank `U_bank_probe_by_layer[l_int]` basis for legacy subspace banks.
        # (3) Caveats: Only include prototypes whose trailing dimension matches `d_model`.
        is_full_d = (
            bool(vt_bank.is_full_d_probe_layer(l_int))
            if hasattr(vt_bank, "is_full_d_probe_layer")
            else False
        )
        if is_full_d:
            for c in vt_bank.clusters:
                protos = c.prototypes_by_layer.get(l_int)
                if protos is not None and protos.size > 0 and protos.shape[-1] == d:
                    cols.append(np.asarray(protos, dtype=np.float64).T)
        else:
            u_probe = vt_bank.U_bank_probe_by_layer.get(l_int)
            if u_probe is not None and u_probe.size > 0 and u_probe.shape[0] == d:
                cols.append(np.asarray(u_probe, dtype=np.float64))
        shell = vt_bank.shell_basis_probe_by_layer.get(l_int)
        if shell is not None and shell.size > 0 and shell.shape[1] > 0:
            cols.append(np.asarray(shell, dtype=np.float64))

    if l_int in vt_bank.steer_layers:
        for c in vt_bank.clusters:
            sl = c.residual_slices_by_layer.get(l_int)
            if sl is None:
                continue
            cols.append(np.asarray(sl.V_steer, dtype=np.float64).T)
            if sl.V_suppress is not None and sl.V_suppress.size > 0:
                cols.append(np.asarray(sl.V_suppress, dtype=np.float64).T)

    if vt_bank.lead_anti_spec is not None and l_int in vt_bank.lead_anti_spec.layers:
        v_anti = vt_bank.lead_anti_spec.V_anti_by_layer.get(l_int)
        if v_anti is not None and v_anti.size > 0:
            cols.append(np.asarray(v_anti, dtype=np.float64).T)

    if include_tap_a and vt_bank.tap_a_spec is not None and l_int in vt_bank.tap_a_spec.probe_layers:
        ta = vt_bank.tap_a_spec
        d_dir = ta.secular_drift_dir_by_layer.get(l_int)
        if d_dir is not None and d_dir.size > 0:
            cols.append(np.asarray(d_dir, dtype=np.float64).reshape(d, 1))
        c_p = ta.cluster_protos_by_layer.get(l_int)
        if c_p is not None and c_p.size > 0:
            cols.append(np.asarray(c_p, dtype=np.float64).T)

    if not cols:
        return np.zeros((d, 0), dtype=np.float64)
    return orthonormalize_columns(cols)


def orthogonalize_slot2_bank_against_slot3(
    s2_bank: Slot2CognitionBank,
    vt_bank: MultiLayerValueTreeBank,
    *,
    project_v_neg: bool = True,
    include_tap_a: bool = True,
) -> Tuple[Slot2CognitionBank, Dict[str, Any]]:
    """
    Non-mutating `#044` Mode-A orthogonalization: clones `s2_bank` and projects every shared
    layer's `u_stance` (and `v_neg` when `project_v_neg=True`) strictly orthogonal to Slot 3's
    layer subspace (`max_cos_after < 1e-8`), strictly preserving `P_T`, `tau`, `sat`,
    `router_mode`, and `router_ema_rho`.
    """
    if not isinstance(s2_bank, Slot2CognitionBank):
        raise TypeError(f"Expected Slot2CognitionBank, got {type(s2_bank).__name__}.")
    if not isinstance(vt_bank, MultiLayerValueTreeBank):
        raise TypeError(f"Expected MultiLayerValueTreeBank, got {type(vt_bank).__name__}.")
    if s2_bank.d_model != vt_bank.d_model:
        raise ValueError(f"d_model mismatch: Slot 2={s2_bank.d_model} != Slot 3={vt_bank.d_model}.")

    s2_out = copy.deepcopy(s2_bank)
    shared_layers: List[int] = []
    per_layer_diag: Dict[str, Any] = {}
    global_max_before = 0.0
    global_max_after = 0.0
    global_max_after_f32 = 0.0

    for l_int in s2_out.layers:
        B3 = extract_slot3_layer_basis(vt_bank, l_int, include_tap_a=include_tap_a)
        if B3.shape[1] == 0:
            continue
        shared_layers.append(l_int)
        lb = s2_out.layer_banks[l_int]
        V_lit64 = lb.V_lit.astype(np.float64)

        # Combine [B3, V_lit] if room remains so u_stance stays orthogonal to both Slot 3 & V_lit
        Q_comb = orthonormalize_columns([B3, V_lit64])
        use_comb = Q_comb.shape[1] < s2_out.d_model

        l_max_before = 0.0
        l_max_after = 0.0
        l_max_after_f32 = 0.0
        min_surv = 1.0

        for cl in lb.clusters:
            u64 = unit_vector_f64(cl.u_stance)
            if np.linalg.norm(u64) > 1e-8:
                cb = float(np.max(np.abs(u64 @ B3)))
                l_max_before = max(l_max_before, cb)
                # Two-pass projection in float64 -> exact orthogonality (< 1e-12)
                u_proj = project_out_orthonormal(u64, Q_comb if use_comb else B3)
                u_proj = project_out_orthonormal(u_proj, B3)
                surv = float(np.linalg.norm(u_proj))
                if surv <= 1e-8 and use_comb:
                    u_proj = project_out_orthonormal(u64, B3)
                    u_proj = project_out_orthonormal(u_proj, B3)
                    surv = float(np.linalg.norm(u_proj))
                min_surv = min(min_surv, surv)
                if surv > 1e-8:
                    u_orth64 = unit_vector_f64(project_out_orthonormal(u_proj / surv, B3))
                    ca64 = float(np.max(np.abs(u_orth64 @ B3)))
                    l_max_after = max(l_max_after, ca64)
                    cl.u_stance = u_orth64.astype(np.float32)
                    ca32 = float(np.max(np.abs(cl.u_stance.astype(np.float64) @ B3)))
                    l_max_after_f32 = max(l_max_after_f32, ca32)

            if project_v_neg:
                vn64 = unit_vector_f64(cl.v_neg)
                if np.linalg.norm(vn64) > 1e-8:
                    cb_n = float(np.max(np.abs(vn64 @ B3)))
                    l_max_before = max(l_max_before, cb_n)
                    q_vn = orthonormalize_columns([B3, V_lit64, cl.u_stance.astype(np.float64)])
                    vn_proj = project_out_orthonormal(vn64, q_vn if q_vn.shape[1] < s2_out.d_model else B3)
                    vn_proj = project_out_orthonormal(vn_proj, B3)
                    surv_n = float(np.linalg.norm(vn_proj))
                    if surv_n > 1e-8:
                        vn_orth64 = unit_vector_f64(project_out_orthonormal(vn_proj / surv_n, B3))
                        l_max_after = max(l_max_after, float(np.max(np.abs(vn_orth64 @ B3))))
                        cl.v_neg = vn_orth64.astype(np.float32)
                        l_max_after_f32 = max(
                            l_max_after_f32, float(np.max(np.abs(cl.v_neg.astype(np.float64) @ B3)))
                        )
                    else:
                        cl.v_neg = np.zeros_like(cl.v_neg, dtype=np.float32)

        global_max_before = max(global_max_before, l_max_before)
        global_max_after = max(global_max_after, l_max_after)
        global_max_after_f32 = max(global_max_after_f32, l_max_after_f32)
        per_layer_diag[str(l_int)] = {
            "slot3_basis_rank": int(B3.shape[1]),
            "max_cos_before": float(l_max_before),
            "max_cos_after": float(l_max_after),
            "max_cos_after_f32": float(l_max_after_f32),
            "min_surviving_norm": float(min_surv),
        }

    s2_out.metadata["cohab_orthogonalized_against_slot3"] = True
    s2_out.metadata["cohab_shared_layers"] = list(shared_layers)
    return s2_out, {
        "shared_layers": shared_layers,
        "max_cos_before": float(global_max_before),
        "max_cos_after": float(global_max_after),
        "max_cos_after_f32": float(global_max_after_f32),
        "project_v_neg": bool(project_v_neg),
        "include_tap_a": bool(include_tap_a),
        "per_layer": per_layer_diag,
    }


def scale_value_tree_bank_doses(
    vt_bank: MultiLayerValueTreeBank,
    *,
    res_scale: float = 0.75,
    max_delta_ratio_scale: Optional[float] = None,
) -> MultiLayerValueTreeBank:
    """
    Non-mutating clone of `vt_bank` scaling `alpha_res_by_layer` by `res_scale` (and
    optionally `max_delta_ratio_by_layer` by `max_delta_ratio_scale`) while preserving
    all topology, Tap-A/Tap-B specs, `lead_anti_spec`, and metadata.
    """
    if not isinstance(vt_bank, MultiLayerValueTreeBank):
        raise TypeError(f"Expected MultiLayerValueTreeBank, got {type(vt_bank).__name__}.")
    scale = float(res_scale)
    if not (math.isfinite(scale) and scale >= 0.0):
        raise ValueError(f"res_scale must be finite and >= 0, got {res_scale}.")

    out = copy.deepcopy(vt_bank)
    for l_int in list(out.alpha_res_by_layer.keys()):
        out.alpha_res_by_layer[l_int] = float(out.alpha_res_by_layer[l_int]) * scale
    if max_delta_ratio_scale is not None:
        m_scale = float(max_delta_ratio_scale)
        if not (math.isfinite(m_scale) and m_scale > 0.0):
            raise ValueError(f"max_delta_ratio_scale must be > 0, got {max_delta_ratio_scale}.")
        for l_int in list(out.max_delta_ratio_by_layer.keys()):
            out.max_delta_ratio_by_layer[l_int] = float(out.max_delta_ratio_by_layer[l_int]) * m_scale
    out.metadata["cohab_res_scale"] = scale
    return out


def apply_cohab_mode_to_banks(
    s2_bank: Slot2CognitionBank,
    s3_bank: MultiLayerValueTreeBank,
    *,
    cohab_mode: str = "mode_a",
    slot3_res_scale: float = 0.75,
    joint_max_delta_ratio: float = 0.18,
    early_joint_max_delta_ratio: float = 0.28,
    project_v_neg: bool = True,
    include_tap_a: bool = True,
) -> Tuple[Slot2CognitionBank, MultiLayerValueTreeBank, Dict[str, Any]]:
    """
    Apply `#044/#050 v2` cohabitation mode (`mode_a` or `mode_b`) to `(s2_bank, s3_bank)`:
      - `mode_a`: runs `orthogonalize_slot2_bank_against_slot3` + `scale_value_tree_bank_doses(res_scale=slot3_res_scale)`.
      - `mode_b`: strictly asserts ZERO shared layers between Slot 2 and Slot 3 (e.g. `L15/18` vs `L20/22/24`).
    Returns `(s2_out, s3_out, cohab_contract_dict)`.
    """
    mode = str(cohab_mode or "mode_a").strip().lower()
    if mode not in LEGAL_COHAB_MODES:
        raise ValueError(f"Unsupported cohab_mode '{cohab_mode}'. Expected one of {LEGAL_COHAB_MODES}.")

    s2_layers = set(s2_bank.layers)
    s3_layers = set(s3_bank.probe_layers) | set(s3_bank.steer_layers)
    if s3_bank.lead_anti_spec is not None:
        s3_layers |= set(s3_bank.lead_anti_spec.layers)
    shared_layers = sorted(s2_layers & s3_layers)

    if mode == "mode_b":
        if shared_layers:
            raise ValueError(
                f"Cohabitation mode_b (hard layer separation) forbids shared layers between "
                f"Slot 2 {sorted(s2_layers)} and Slot 3 {sorted(s3_layers)}; overlap={shared_layers}."
            )
        s2_out = copy.deepcopy(s2_bank)
        s3_out = copy.deepcopy(s3_bank)
        contract = {
            "cohab_mode": "mode_b",
            "slot2_layers": sorted(s2_layers),
            "slot3_layers": sorted(s3_layers),
            "shared_layers": [],
            "slot3_res_scale": 1.0,
            "ortho_diag": None,
            "layer_order": list(LEGAL_SLOT_NAMES),
            "joint_max_delta_ratio": float(joint_max_delta_ratio),
            "early_joint_max_delta_ratio": float(early_joint_max_delta_ratio),
        }
        return s2_out, s3_out, contract

    s2_out, ortho_diag = orthogonalize_slot2_bank_against_slot3(
        s2_bank,
        s3_bank,
        project_v_neg=project_v_neg,
        include_tap_a=include_tap_a,
    )
    s3_out = scale_value_tree_bank_doses(s3_bank, res_scale=slot3_res_scale)
    contract = {
        "cohab_mode": "mode_a",
        "slot2_layers": sorted(s2_layers),
        "slot3_layers": sorted(s3_layers),
        "shared_layers": shared_layers,
        "slot3_res_scale": float(slot3_res_scale),
        "ortho_diag": ortho_diag,
        "layer_order": list(LEGAL_SLOT_NAMES),
        "joint_max_delta_ratio": float(joint_max_delta_ratio),
        "early_joint_max_delta_ratio": float(early_joint_max_delta_ratio),
    }
    return s2_out, s3_out, contract


# ---------------------------------------------------------------------------
# Multi-Slot Hook Composition (NumPy / PyTorch / MLX Native)
# ---------------------------------------------------------------------------


def _call_early_token_mask_provider(
    provider: Callable[..., Optional[np.ndarray]],
    layer: int,
    seq_len: int,
) -> Optional[np.ndarray]:
    """Invoke `early_token_mask_provider` flexibly (`(seq_len, layer=l)` or `(layer, seq_len)` or `(seq_len)`)."""
    try:
        sig = inspect.signature(provider)
        params = list(sig.parameters.values())
        if "layer" in sig.parameters:
            return provider(seq_len, layer=layer)
        if len(params) >= 2:
            return provider(layer, seq_len)
        return provider(seq_len)
    except (TypeError, ValueError):
        try:
            return provider(layer, seq_len)
        except TypeError:
            return provider(seq_len)


def _compute_per_position_cap_np(
    seq_len: int,
    *,
    layer: int,
    base_cap: float,
    early_cap: Optional[float],
    early_window_steps: int,
    early_decay_steps: int,
    step_provider: Optional[Callable[[], int]],
    early_token_mask_provider: Optional[Callable[..., Optional[np.ndarray]]],
) -> np.ndarray:
    """Return `[seq_len]` float32 per-position L2 norm ceiling."""
    caps = np.full((seq_len,), float(base_cap), dtype=np.float32)
    if early_cap is None or float(early_cap) <= float(base_cap):
        return caps

    step = int(step_provider()) if step_provider is not None else 0
    if step <= 0:
        if early_token_mask_provider is not None:
            mask = _call_early_token_mask_provider(early_token_mask_provider, layer, seq_len)
            if mask is not None:
                m_bool = np.asarray(mask, dtype=bool).reshape(-1)
                if m_bool.shape[0] == seq_len:
                    caps = np.where(m_bool, float(early_cap), float(base_cap)).astype(np.float32)
        return caps

    if step <= int(early_window_steps):
        caps.fill(float(early_cap))
        return caps

    if int(early_decay_steps) > 0:
        off = step - int(early_window_steps)
        if off < int(early_decay_steps):
            w = 0.5 * (1.0 + math.cos(math.pi * off / float(early_decay_steps)))
            val = float(base_cap + w * (float(early_cap) - float(base_cap)))
            caps.fill(val)
    return caps


def compose_decoupled_multi_slot_hooks(
    *,
    slot2_mods: Optional[Mapping[int, Callable[[Any], Any]]] = None,
    style_mods: Optional[Mapping[int, Callable[[Any], Any]]] = None,
    slot3_mods: Optional[Mapping[int, Callable[[Any], Any]]] = None,
    order: Sequence[str] = LEGAL_SLOT_NAMES,
    shared_layers: Optional[Iterable[int]] = None,
    joint_max_delta_ratio: Optional[float] = 0.18,
    joint_audit_by_layer: Optional[Dict[int, Dict[str, Any]]] = None,
    parallel_clean_readout: bool = False,
    dynamic_ortho_mode: Optional[str] = None,
    dynamic_ortho_audit_by_layer: Optional[Dict[int, Dict[str, Any]]] = None,
    early_joint_max_delta_ratio: Optional[float] = None,
    early_joint_window_steps: int = 16,
    early_joint_decay_steps: int = 8,
    step_provider: Optional[Callable[[], int]] = None,
    early_token_mask_provider: Optional[Callable[..., Optional[np.ndarray]]] = None,
) -> Dict[int, Callable[[Any], Any]]:
    """
    Compose Slot 2, Style, and Slot 3 per-layer modifiers in fixed deterministic order
    `("slot2", "style", "slot3")` with native `NumPy`, `PyTorch`, and `MLX` support:
      - Enforces `style_before_attitude` whenever both `style` and `slot3` appear in `order`.
      - Applies per-position joint L2 norm ceiling (`joint_max_delta_ratio`, optionally
        relaxed to `early_joint_max_delta_ratio` strictly on Token-0 & lead decode window).
      - Preserves exact zero on untouched / spliced tokens (`spliced_delta == 0.0`).
    """
    order_list = [str(s).strip().lower() for s in order]
    for s in order_list:
        if s not in LEGAL_SLOT_NAMES:
            raise ValueError(f"Unsupported slot name '{s}' in order={order}. Expected subset of {LEGAL_SLOT_NAMES}.")
    if "style" in order_list and "slot3" in order_list:
        if order_list.index("style") > order_list.index("slot3"):
            raise ValueError(
                f"Cartridge v2.6 contract requires 'style' before 'slot3' (style_before_attitude), got order={order_list}."
            )

    mods_by_slot: Dict[str, Mapping[int, Callable[[Any], Any]]] = {
        "slot2": {int(k): v for k, v in (slot2_mods or {}).items()},
        "style": {int(k): v for k, v in (style_mods or {}).items()},
        "slot3": {int(k): v for k, v in (slot3_mods or {}).items()},
    }

    all_layers = sorted(
        set(mods_by_slot["slot2"].keys())
        | set(mods_by_slot["style"].keys())
        | set(mods_by_slot["slot3"].keys())
    )
    shared_set = {int(l) for l in shared_layers} if shared_layers is not None else None
    dyn_mode = str(dynamic_ortho_mode).strip().lower() if dynamic_ortho_mode else None

    composed: Dict[int, Callable[[Any], Any]] = {}
    for l_int in all_layers:
        active_chain: List[Tuple[str, Callable[[Any], Any]]] = [
            (slot_name, mods_by_slot[slot_name][l_int])
            for slot_name in order_list
            if l_int in mods_by_slot[slot_name]
        ]
        should_cap = joint_max_delta_ratio is not None and (
            shared_set is None or l_int in shared_set or len(active_chain) > 1
        )

        def _make_layer_mod(
            target_l: int,
            chain: List[Tuple[str, Callable[[Any], Any]]],
            apply_cap: bool,
        ) -> Callable[[Any], Any]:
            def _mod(h: Any) -> Any:
                is_torch = _is_torch_tensor(h)
                is_mlx = _is_mlx_array(h) or hasattr(h, "_mx_shim")
                mx_mod = h._mx_shim if hasattr(h, "_mx_shim") else None
                orig_dtype = h.dtype
                squeeze_b = len(h.shape) == 2

                # Fast path: single modifier with no cap and no dynamic ortho
                if len(chain) == 1 and not apply_cap and dyn_mode is None:
                    return chain[0][1](h)

                h0 = h
                deltas_by_slot: Dict[str, Any] = {}

                if parallel_clean_readout:
                    for slot_name, fn in chain:
                        out_s = fn(h0)
                        deltas_by_slot[slot_name] = out_s - h0
                else:
                    h_cur = h0
                    for slot_name, fn in chain:
                        h_next = fn(h_cur)
                        deltas_by_slot[slot_name] = h_next - h_cur
                        h_cur = h_next

                # Optional dynamic per-token orthogonalization (e.g., slot2_orth_to_slot3)
                if (
                    dyn_mode == "slot2_orth_to_slot3"
                    and "slot2" in deltas_by_slot
                    and "slot3" in deltas_by_slot
                ):
                    d2 = deltas_by_slot["slot2"]
                    d3 = deltas_by_slot["slot3"]
                    if is_torch:
                        import torch

                        d2_f = d2.to(dtype=torch.float32)
                        d3_f = d3.to(dtype=torch.float32)
                        n3_sq = torch.sum(d3_f * d3_f, dim=-1, keepdim=True)
                        dot = torch.sum(d2_f * d3_f, dim=-1, keepdim=True)
                        proj = torch.where(n3_sq > 1e-12, (dot / torch.clamp(n3_sq, min=1e-12)) * d3_f, torch.zeros_like(d2_f))
                        d2_new = d2_f - proj
                        deltas_by_slot["slot2"] = d2_new.to(dtype=orig_dtype)
                        if dynamic_ortho_audit_by_layer is not None:
                            n2_sq = torch.sum(d2_f * d2_f, dim=-1)
                            cos_b = torch.where(
                                (n2_sq > 1e-12) & (n3_sq[..., 0] > 1e-12),
                                torch.abs(dot[..., 0]) / (torch.sqrt(torch.clamp(n2_sq, min=1e-12)) * torch.sqrt(torch.clamp(n3_sq[..., 0], min=1e-12))),
                                torch.zeros_like(n2_sq),
                            )
                            rec = dynamic_ortho_audit_by_layer.setdefault(target_l, {"calls": 0, "max_abs_cos_before": 0.0})
                            rec["calls"] += 1
                            rec["max_abs_cos_before"] = max(float(rec["max_abs_cos_before"]), float(cos_b.max().item()))
                    elif is_mlx:
                        mx = mx_mod if mx_mod is not None else __import__("mlx.core", fromlist=["*"])
                        d2_f = d2.astype(mx.float32)
                        d3_f = d3.astype(mx.float32)
                        n3_sq = mx.sum(d3_f * d3_f, axis=-1, keepdims=True)
                        dot = mx.sum(d2_f * d3_f, axis=-1, keepdims=True)
                        proj = mx.where(n3_sq > 1e-12, (dot / mx.maximum(n3_sq, 1e-12)) * d3_f, 0.0)
                        d2_new = d2_f - proj
                        deltas_by_slot["slot2"] = d2_new.astype(orig_dtype)
                        if dynamic_ortho_audit_by_layer is not None:
                            n2_sq = mx.sum(d2_f * d2_f, axis=-1)
                            cos_b = mx.where(
                                (n2_sq > 1e-12) & (n3_sq[..., 0] > 1e-12),
                                mx.abs(dot[..., 0]) / (mx.sqrt(mx.maximum(n2_sq, 1e-12)) * mx.sqrt(mx.maximum(n3_sq[..., 0], 1e-12))),
                                0.0,
                            )
                            cb_arr = mx.max(cos_b)
                            mx.eval(cb_arr)
                            rec = dynamic_ortho_audit_by_layer.setdefault(target_l, {"calls": 0, "max_abs_cos_before": 0.0})
                            rec["calls"] += 1
                            rec["max_abs_cos_before"] = max(float(rec["max_abs_cos_before"]), float(cb_arr.item()))
                    else:
                        d2_f = np.asarray(d2, dtype=np.float32)
                        d3_f = np.asarray(d3, dtype=np.float32)
                        n3_sq = np.sum(d3_f * d3_f, axis=-1, keepdims=True)
                        dot = np.sum(d2_f * d3_f, axis=-1, keepdims=True)
                        proj = np.where(n3_sq > 1e-12, (dot / np.maximum(n3_sq, 1e-12)) * d3_f, 0.0)
                        d2_new = d2_f - proj
                        deltas_by_slot["slot2"] = d2_new.astype(orig_dtype, copy=False)
                        if dynamic_ortho_audit_by_layer is not None:
                            n2_sq = np.sum(d2_f * d2_f, axis=-1)
                            cos_b = np.where(
                                (n2_sq > 1e-12) & (n3_sq[..., 0] > 1e-12),
                                np.abs(dot[..., 0]) / (np.sqrt(np.maximum(n2_sq, 1e-12)) * np.sqrt(np.maximum(n3_sq[..., 0], 1e-12))),
                                0.0,
                            )
                            rec = dynamic_ortho_audit_by_layer.setdefault(target_l, {"calls": 0, "max_abs_cos_before": 0.0})
                            rec["calls"] += 1
                            rec["max_abs_cos_before"] = max(float(rec["max_abs_cos_before"]), float(np.max(cos_b)))

                # Combine slot deltas in float32 for precision
                if is_torch:
                    import torch

                    h0_f32 = h0.to(dtype=torch.float32)
                    delta_total = torch.zeros_like(h0_f32)
                    for slot_name, _ in chain:
                        delta_total = delta_total + deltas_by_slot[slot_name].to(dtype=torch.float32)

                    seq_len = int(h0_f32.shape[-2])
                    h_norm = torch.sqrt(torch.clamp(torch.sum(h0_f32 * h0_f32, dim=-1, keepdim=True), min=0.0)) + 1e-6
                    d_norm = torch.sqrt(torch.clamp(torch.sum(delta_total * delta_total, dim=-1, keepdim=True), min=0.0))
                    raw_ratio = float((d_norm / h_norm).max().item()) if d_norm.numel() > 0 else 0.0
                    capped_any = False

                    if apply_cap and joint_max_delta_ratio is not None:
                        caps_np = _compute_per_position_cap_np(
                            seq_len,
                            layer=target_l,
                            base_cap=float(joint_max_delta_ratio),
                            early_cap=early_joint_max_delta_ratio,
                            early_window_steps=early_joint_window_steps,
                            early_decay_steps=early_joint_decay_steps,
                            step_provider=step_provider,
                            early_token_mask_provider=early_token_mask_provider,
                        )
                        caps_t = torch.from_numpy(caps_np).to(device=h0_f32.device, dtype=torch.float32)
                        caps_t = caps_t[:, None] if squeeze_b else caps_t[None, :, None]
                        max_d = caps_t * h_norm
                        safe_dn = torch.clamp(d_norm, min=1e-12)
                        scale = torch.where(d_norm > 0.0, torch.clamp(max_d / safe_dn, max=1.0), torch.ones_like(d_norm))
                        capped_any = bool((scale < 0.999999).any().item())
                        delta_total = delta_total * scale

                    final_d_norm = torch.sqrt(torch.clamp(torch.sum(delta_total * delta_total, dim=-1, keepdim=True), min=0.0))
                    eff_ratio = float((final_d_norm / h_norm).max().item()) if final_d_norm.numel() > 0 else 0.0
                    out = (h0_f32 + delta_total).to(dtype=orig_dtype)
                elif is_mlx:
                    mx = mx_mod if mx_mod is not None else __import__("mlx.core", fromlist=["*"])
                    h0_f32 = h0.astype(mx.float32)
                    delta_total = mx.zeros_like(h0_f32)
                    for slot_name, _ in chain:
                        delta_total = delta_total + deltas_by_slot[slot_name].astype(mx.float32)

                    seq_len = int(h0_f32.shape[-2])
                    h_norm = mx.sqrt(mx.maximum(mx.sum(h0_f32 * h0_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
                    d_norm = mx.sqrt(mx.maximum(mx.sum(delta_total * delta_total, axis=-1, keepdims=True), 0.0))
                    rr_arr = mx.max(d_norm / h_norm)
                    mx.eval(rr_arr)
                    raw_ratio = float(rr_arr.item())
                    capped_any = False

                    if apply_cap and joint_max_delta_ratio is not None:
                        caps_np = _compute_per_position_cap_np(
                            seq_len,
                            layer=target_l,
                            base_cap=float(joint_max_delta_ratio),
                            early_cap=early_joint_max_delta_ratio,
                            early_window_steps=early_joint_window_steps,
                            early_decay_steps=early_joint_decay_steps,
                            step_provider=step_provider,
                            early_token_mask_provider=early_token_mask_provider,
                        )
                        caps_m = mx.array(caps_np, dtype=mx.float32)
                        caps_m = caps_m[:, None] if squeeze_b else caps_m[None, :, None]
                        max_d = caps_m * h_norm
                        safe_dn = mx.maximum(d_norm, 1e-12)
                        scale = mx.where(d_norm > 0.0, mx.minimum(1.0, max_d / safe_dn), 1.0)
                        ms_arr = mx.min(scale)
                        mx.eval(ms_arr)
                        capped_any = float(ms_arr.item()) < 0.999999
                        delta_total = delta_total * scale

                    final_d_norm = mx.sqrt(mx.maximum(mx.sum(delta_total * delta_total, axis=-1, keepdims=True), 0.0))
                    er_arr = mx.max(final_d_norm / h_norm)
                    mx.eval(er_arr)
                    eff_ratio = float(er_arr.item())
                    out = (h0_f32 + delta_total).astype(orig_dtype)
                else:
                    h0_f32 = np.asarray(h0, dtype=np.float32)
                    delta_total = np.zeros_like(h0_f32, dtype=np.float32)
                    for slot_name, _ in chain:
                        delta_total = delta_total + np.asarray(deltas_by_slot[slot_name], dtype=np.float32)

                    seq_len = int(h0_f32.shape[-2])
                    h_norm = np.sqrt(np.maximum(np.sum(h0_f32 * h0_f32, axis=-1, keepdims=True), 0.0)) + 1e-6
                    d_norm = np.sqrt(np.maximum(np.sum(delta_total * delta_total, axis=-1, keepdims=True), 0.0))
                    raw_ratio = float(np.max(d_norm / h_norm)) if d_norm.size > 0 else 0.0
                    capped_any = False

                    if apply_cap and joint_max_delta_ratio is not None:
                        caps_np = _compute_per_position_cap_np(
                            seq_len,
                            layer=target_l,
                            base_cap=float(joint_max_delta_ratio),
                            early_cap=early_joint_max_delta_ratio,
                            early_window_steps=early_joint_window_steps,
                            early_decay_steps=early_joint_decay_steps,
                            step_provider=step_provider,
                            early_token_mask_provider=early_token_mask_provider,
                        )
                        caps_b = caps_np[:, None] if squeeze_b else caps_np[None, :, None]
                        max_d = caps_b * h_norm
                        safe_dn = np.maximum(d_norm, 1e-12)
                        scale = np.where(d_norm > 0.0, np.minimum(1.0, max_d / safe_dn), 1.0).astype(np.float32)
                        capped_any = bool(np.any(scale < 0.999999))
                        delta_total = delta_total * scale

                    final_d_norm = np.sqrt(np.maximum(np.sum(delta_total * delta_total, axis=-1, keepdims=True), 0.0))
                    eff_ratio = float(np.max(final_d_norm / h_norm)) if final_d_norm.size > 0 else 0.0
                    out = (h0_f32 + delta_total).astype(orig_dtype, copy=False)

                if joint_audit_by_layer is not None:
                    rec = joint_audit_by_layer.setdefault(
                        target_l,
                        {
                            "calls": 0,
                            "cap_hits": 0,
                            "max_raw_ratio": 0.0,
                            "max_effective_ratio": 0.0,
                            "slots": [sn for sn, _ in chain],
                        },
                    )
                    rec["calls"] += 1
                    if capped_any:
                        rec["cap_hits"] += 1
                    rec["max_raw_ratio"] = max(float(rec["max_raw_ratio"]), raw_ratio)
                    rec["max_effective_ratio"] = max(float(rec["max_effective_ratio"]), eff_ratio)

                return out

            return _mod

        composed[l_int] = _make_layer_mod(l_int, active_chain, should_cap)

    return composed


def summarize_joint_delta_audit(
    joint_audit_by_layer: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-layer joint L2 delta norm audit metrics."""
    per_layer = {str(int(k)): dict(v) for k, v in sorted(joint_audit_by_layer.items())}
    total_calls = sum(int(v.get("calls", 0)) for v in joint_audit_by_layer.values())
    total_cap_hits = sum(int(v.get("cap_hits", 0)) for v in joint_audit_by_layer.values())
    max_raw = max((float(v.get("max_raw_ratio", 0.0)) for v in joint_audit_by_layer.values()), default=0.0)
    max_eff = max((float(v.get("max_effective_ratio", 0.0)) for v in joint_audit_by_layer.values()), default=0.0)
    return {
        "total_calls": total_calls,
        "total_cap_hits": total_cap_hits,
        "max_raw_ratio": max_raw,
        "max_effective_ratio": max_eff,
        "per_layer": per_layer,
    }


def summarize_dynamic_ortho_audit(
    dynamic_ortho_audit_by_layer: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-layer dynamic orthogonalization telemetry."""
    per_layer = {str(int(k)): dict(v) for k, v in sorted(dynamic_ortho_audit_by_layer.items())}
    total_calls = sum(int(v.get("calls", 0)) for v in dynamic_ortho_audit_by_layer.values())
    max_cos = max((float(v.get("max_abs_cos_before", 0.0)) for v in dynamic_ortho_audit_by_layer.values()), default=0.0)
    return {
        "total_calls": total_calls,
        "max_abs_cos_before": max_cos,
        "per_layer": per_layer,
    }


__all__ = [
    "LEGAL_COHAB_MODES",
    "LEGAL_SLOT_NAMES",
    "apply_cohab_mode_to_banks",
    "compose_decoupled_multi_slot_hooks",
    "extract_slot3_layer_basis",
    "orthogonalize_slot2_bank_against_slot3",
    "scale_value_tree_bank_doses",
    "summarize_dynamic_ortho_audit",
    "summarize_joint_delta_audit",
]
