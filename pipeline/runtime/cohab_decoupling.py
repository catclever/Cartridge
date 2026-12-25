"""
Slot 2 × Slot 3 Decoupled Cohabitation Primitives (`#044` + `#048` + `#050 v2`)
(`pipeline/runtime/cohab_decoupling.py`).

Supports both:
  - **Mode A (`ortho_strategy="dynamic_active_delta"` default, `#048`)**:
    1) Zero compile-time static basis amputation (`100%` of Slot 2 `u_stance` & `v_neg` preserved on disk,
       enabling lossless cross-cartridge mixing without recompilation).
    2) Natural low-dose regression (`{15: 0.10, 20: 0.12, 22: 0.12}`) via `calibrate_slot2_natural_low_dose`,
       paired with `scale_value_tree_bank_doses(res_scale=0.75)`.
    3) **Parallel Clean Readout** (`parallel_clean_readout=True`, preserving `style_before_attitude`) +
       **Runtime 1D `active_delta` Dynamic On-Demand Orthogonalization** (`project_out_active_delta_1d`):
       when Slot 3 is dormant (`||delta_s3|| <= 1e-7`), Slot 2 retains `100.0%` of its vector untouched;
       when Slot 3 is active (`||delta_s3|| > 1e-7`), strips ONLY the 1D active direction `u_3 = delta_s3 / ||delta_s3||`
       via two-pass `float32` Gram-Schmidt (`|cos_after| < 1e-6`).
    4) Opt-in legacy `ortho_strategy="static_union"` (`orthogonalize_slot2_bank_against_slot3`) retained
       strictly when explicitly requested.
  - **Mode B (Hard Layer-Separated Hot-Plug)**: asserts zero shared layers between Slot 2
    (e.g. `L15/18`) and Slot 3 (e.g. `L20/22/24`).
  - **Multi-Slot Hook Composition (`compose_decoupled_multi_slot_hooks`)**: native `NumPy`,
    `PyTorch`, and `MLX` execution with fixed `("slot2", "style", "slot3")` order (preserving
    `style_before_attitude`), per-position joint L2 norm cap (`0.18` steady / `0.28` Token-0 &
    lead window), `parallel_clean_readout`, 1D `active_delta` dynamic orthogonalization, and exact
    zero preservation on untouched/spliced positions (`spliced_delta == 0.0`).
"""

from __future__ import annotations

import copy
import inspect
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pipeline.runtime.book_activator import BookActivatorSlot2Bank
from pipeline.runtime.slot2_cognition import (
    Slot2CognitionBank,
    orthonormalize_columns,
    project_out_orthonormal,
    unit_vector_f64,
)
from pipeline.runtime.slot3_attitude import MultiLayerValueTreeBank

LEGAL_COHAB_MODES: Tuple[str, ...] = ("mode_a", "mode_b")
LEGAL_SLOT_NAMES: Tuple[str, ...] = ("slot2", "style", "slot3")
LEGAL_DYNAMIC_ORTHO_MODES: Tuple[str, ...] = ("active_delta", "slot2_orth_to_slot3", "none")
LEGAL_ORTHO_STRATEGIES: Tuple[str, ...] = ("dynamic_active_delta", "static_union", "none")
NATURAL_MODE_A_ALPHA_BY_LAYER: Dict[int, float] = {15: 0.10, 20: 0.12, 22: 0.12}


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
    Opt-in legacy `#044` static-union Mode-A orthogonalization (`ortho_strategy="static_union"`):
    clones `s2_bank` and projects every shared layer's `u_stance` (and `v_neg` when `project_v_neg=True`)
    strictly orthogonal to Slot 3's layer subspace (`max_cos_after < 1e-8`), strictly preserving
    `P_T`, `tau`, `sat`, `tau_chat`, `sat_chat`, `router_mode`, and `router_ema_rho`.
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
    s2_out.metadata["cohab_ortho_strategy"] = "static_union"
    s2_out.metadata["cohab_shared_layers"] = list(shared_layers)
    return s2_out, {
        "strategy": "static_union",
        "static_amputation": True,
        "shared_layers": shared_layers,
        "max_cos_before": float(global_max_before),
        "max_cos_after": float(global_max_after),
        "max_cos_after_f32": float(global_max_after_f32),
        "project_v_neg": bool(project_v_neg),
        "include_tap_a": bool(include_tap_a),
        "per_layer": per_layer_diag,
    }


# [UPGRADE / BUG FIX #048 - Runtime 1D `active_delta` Dynamic Orthogonalization & Natural Low-Dose Regression]
# (1) Problem Fixed: Compile-time static orthogonalization (`orthogonalize_slot2_bank_against_slot3`)
#     amputated ~50-65% of Slot 2 `u_stance` norm against the entire union of all Slot 3 probe/steer/Tap-A
#     subspaces (even when Slot 3 was completely dormant on a turn!), coupled Slot 2 weights to a specific
#     Slot 3 card on disk (breaking zero-recompile cross-card mixing), and required inflated `0.14/0.16/0.16`
#     compensating doses; meanwhile sequential hook readout let Slot 2's residual delta pollute Slot 3's
#     probe/steer input on shared layers `L20/L22`.
# (2) Method / Logic Used:
#     - Keep 100% of Slot 2 `u_stance` & `v_neg` un-amputated on disk and regress Mode A doses to natural
#       low-dose `{15: 0.10, 20: 0.12, 22: 0.12}` (`calibrate_slot2_natural_low_dose`).
#     - Read clean `h_in` in parallel for Slot 2 and Slot 3 on shared layers (while strictly preserving
#       `style_before_attitude` on `L24`), then project Slot 2's per-token delta orthogonal ONLY to
#       Slot 3's actual 1D active delta `d_ref` via two-pass `float32` Gram-Schmidt (`project_out_active_delta_1d`)
#       strictly on co-active tokens (`||d_ref|| > 1e-7`), returning bit-exact `d_target` whenever Slot 3 is dormant.
# (3) Caveats for Subsequent Development:
#     - Never re-introduce `beta_neg`-triggered `0.14/0.16/0.16` dose inflation in Mode A.
#     - Always preserve `d_target` bit-for-bit where `||d_ref|| <= eps` or `||d_target|| <= eps` so dormant
#       retention stays exact `1.0` and spliced/sink tokens retain exact `0.0` delta.


def _update_dynamic_ortho_audit_record(
    audit_by_layer: Dict[int, Dict[str, Any]],
    layer: int,
    *,
    n_s2_act: int,
    n_coact: int,
    n_dorm: int,
    max_cb: float,
    max_ca: float,
    sum_ret: float,
    min_ret: float,
) -> None:
    l_key = int(layer)
    rec = audit_by_layer.setdefault(
        l_key,
        {
            "calls": 0,
            "s2_active_tokens": 0,
            "coactive_tokens": 0,
            "dormant_s3_tokens": 0,
            "max_abs_cos_before": 0.0,
            "max_abs_cos_after": 0.0,
            "min_retention_ratio": 1.0,
            "mean_retention_ratio": 1.0,
            "_sum_retention": 0.0,
            "_count_retention": 0,
        },
    )
    rec["calls"] = int(rec.get("calls", 0)) + 1
    rec["s2_active_tokens"] = int(rec.get("s2_active_tokens", 0)) + int(n_s2_act)
    rec["coactive_tokens"] = int(rec.get("coactive_tokens", 0)) + int(n_coact)
    rec["dormant_s3_tokens"] = int(rec.get("dormant_s3_tokens", 0)) + int(n_dorm)
    if n_coact > 0:
        rec["max_abs_cos_before"] = max(float(rec.get("max_abs_cos_before", 0.0)), float(max_cb))
        rec["max_abs_cos_after"] = max(float(rec.get("max_abs_cos_after", 0.0)), float(max_ca))
    if n_s2_act > 0:
        prev_cnt = int(rec.get("_count_retention", 0))
        prev_min = float(rec.get("min_retention_ratio", 1.0)) if prev_cnt > 0 else 1.0
        rec["min_retention_ratio"] = min(prev_min, float(min_ret))
        rec["_sum_retention"] = float(rec.get("_sum_retention", 0.0)) + float(sum_ret)
        rec["_count_retention"] = prev_cnt + int(n_s2_act)
        rec["mean_retention_ratio"] = float(rec["_sum_retention"]) / float(rec["_count_retention"])
    elif int(rec.get("_count_retention", 0)) == 0:
        rec["min_retention_ratio"] = 1.0
        rec["mean_retention_ratio"] = 1.0


def project_out_active_delta_1d(
    d_target: Any,
    d_ref: Any,
    *,
    eps: float = 1e-7,
    layer: Optional[int] = None,
    audit_by_layer: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Any:
    """
    Runtime 1D `active_delta` dynamic on-demand orthogonalization (`#048`):
      - Native `PyTorch`, `MLX` (including `_mx_shim`), and `NumPy` execution in `float32`,
        returning the exact dtype of `d_target`.
      - Where `||d_ref||_2 <= eps`: preserves **bit-exact `d_target`** (`100.0%` retention, zero drift).
      - Where `||d_ref||_2 > eps`: strips ONLY the 1D active unit vector `u_ref = d_ref / ||d_ref||_2`
        via two-pass `float32` Gram-Schmidt (`|<d_perp, d_ref>| / (||d_perp|| ||d_ref||) < 1e-6`).
    """
    eps_f = float(eps)

    if _is_torch_tensor(d_target):
        import torch

        orig_dtype = d_target.dtype
        d_t_f32 = d_target.to(dtype=torch.float32)
        d_r_f32 = d_ref.to(device=d_t_f32.device, dtype=torch.float32)

        n_t = torch.sqrt(torch.clamp(torch.sum(d_t_f32 * d_t_f32, dim=-1, keepdim=True), min=0.0))
        n_r = torch.sqrt(torch.clamp(torch.sum(d_r_f32 * d_r_f32, dim=-1, keepdim=True), min=0.0))
        ref_active = n_r > eps_f
        t_active = n_t > eps_f
        coactive = t_active & ref_active

        u_ref = torch.where(
            ref_active,
            d_r_f32 / torch.clamp(n_r, min=1e-12),
            torch.zeros_like(d_r_f32),
        )
        d1 = d_t_f32 - torch.sum(d_t_f32 * u_ref, dim=-1, keepdim=True) * u_ref
        d2 = d1 - torch.sum(d1 * u_ref, dim=-1, keepdim=True) * u_ref
        d_perp_f32 = torch.where(ref_active, d2, d_t_f32)
        out = torch.where(ref_active, torch.where(t_active, d2.to(dtype=orig_dtype), d_target), d_target)

        if audit_by_layer is not None and layer is not None:
            n_perp = torch.where(
                ref_active,
                torch.sqrt(torch.clamp(torch.sum(d_perp_f32 * d_perp_f32, dim=-1, keepdim=True), min=0.0)),
                n_t,
            )
            t_act_1d = t_active[..., 0]
            r_dorm_1d = n_r[..., 0] <= eps_f
            co_1d = coactive[..., 0]
            dorm_1d = t_act_1d & r_dorm_1d

            n_s2_act = int(t_act_1d.sum().item())
            n_coact = int(co_1d.sum().item())
            n_dorm = int(dorm_1d.sum().item())

            if n_coact > 0:
                dot_b = torch.abs(torch.sum(d_t_f32 * d_r_f32, dim=-1))
                den_b = torch.clamp(n_t[..., 0] * n_r[..., 0], min=1e-20)
                max_cb = float(torch.where(co_1d, dot_b / den_b, torch.zeros_like(dot_b)).max().item())

                perp_pos_1d = co_1d & (n_perp[..., 0] > eps_f)
                dot_a = torch.abs(torch.sum(d_perp_f32 * d_r_f32, dim=-1))
                den_a = torch.clamp(n_perp[..., 0] * n_r[..., 0], min=1e-20)
                max_ca = float(torch.where(perp_pos_1d, dot_a / den_a, torch.zeros_like(dot_a)).max().item())
            else:
                max_cb = 0.0
                max_ca = 0.0

            if n_s2_act > 0:
                ret_raw = torch.clamp(n_perp[..., 0] / torch.clamp(n_t[..., 0], min=1e-12), min=0.0, max=1.0)
                sum_ret = float(torch.where(t_act_1d, ret_raw, torch.zeros_like(ret_raw)).sum().item())
                min_ret = float(torch.where(t_act_1d, ret_raw, torch.full_like(ret_raw, 2.0)).min().item())
            else:
                sum_ret = 0.0
                min_ret = 1.0

            _update_dynamic_ortho_audit_record(
                audit_by_layer,
                int(layer),
                n_s2_act=n_s2_act,
                n_coact=n_coact,
                n_dorm=n_dorm,
                max_cb=max_cb,
                max_ca=max_ca,
                sum_ret=sum_ret,
                min_ret=min_ret,
            )
        return out

    if _is_mlx_array(d_target) or hasattr(d_target, "_mx_shim"):
        mx = (
            d_target._mx_shim
            if hasattr(d_target, "_mx_shim")
            else (d_ref._mx_shim if hasattr(d_ref, "_mx_shim") else __import__("mlx.core", fromlist=["*"]))
        )
        orig_dtype = d_target.dtype
        d_t_f32 = d_target.astype(mx.float32)
        d_r_f32 = d_ref.astype(mx.float32)

        n_t = mx.sqrt(mx.maximum(mx.sum(d_t_f32 * d_t_f32, axis=-1, keepdims=True), 0.0))
        n_r = mx.sqrt(mx.maximum(mx.sum(d_r_f32 * d_r_f32, axis=-1, keepdims=True), 0.0))
        ref_active = n_r > eps_f
        t_active = n_t > eps_f
        coactive = t_active & ref_active

        u_ref = mx.where(ref_active, d_r_f32 / mx.maximum(n_r, 1e-12), 0.0)
        d1 = d_t_f32 - mx.sum(d_t_f32 * u_ref, axis=-1, keepdims=True) * u_ref
        d2 = d1 - mx.sum(d1 * u_ref, axis=-1, keepdims=True) * u_ref
        d_perp_f32 = mx.where(ref_active, d2, d_t_f32)
        out = mx.where(ref_active, mx.where(t_active, d2.astype(orig_dtype), d_target), d_target)

        if audit_by_layer is not None and layer is not None:
            n_perp = mx.where(
                ref_active,
                mx.sqrt(mx.maximum(mx.sum(d_perp_f32 * d_perp_f32, axis=-1, keepdims=True), 0.0)),
                n_t,
            )
            t_act_1d = t_active[..., 0]
            r_dorm_1d = n_r[..., 0] <= eps_f
            co_1d = coactive[..., 0]
            dorm_1d = t_act_1d & r_dorm_1d

            s2_cnt_arr = mx.sum(t_act_1d.astype(mx.int32))
            co_cnt_arr = mx.sum(co_1d.astype(mx.int32))
            dorm_cnt_arr = mx.sum(dorm_1d.astype(mx.int32))

            dot_b = mx.abs(mx.sum(d_t_f32 * d_r_f32, axis=-1))
            den_b = mx.maximum(n_t[..., 0] * n_r[..., 0], 1e-20)
            cos_b_arr = mx.max(mx.where(co_1d, dot_b / den_b, 0.0))

            perp_pos_1d = co_1d & (n_perp[..., 0] > eps_f)
            dot_a = mx.abs(mx.sum(d_perp_f32 * d_r_f32, axis=-1))
            den_a = mx.maximum(n_perp[..., 0] * n_r[..., 0], 1e-20)
            cos_a_arr = mx.max(mx.where(perp_pos_1d, dot_a / den_a, 0.0))

            ret_raw = mx.clip(n_perp[..., 0] / mx.maximum(n_t[..., 0], 1e-12), 0.0, 1.0)
            sum_ret_arr = mx.sum(mx.where(t_act_1d, ret_raw, 0.0))
            min_ret_arr = mx.min(mx.where(t_act_1d, ret_raw, 2.0))

            mx.eval(s2_cnt_arr, co_cnt_arr, dorm_cnt_arr, cos_b_arr, cos_a_arr, sum_ret_arr, min_ret_arr)
            n_s2_act = int(s2_cnt_arr.item())
            n_coact = int(co_cnt_arr.item())
            n_dorm = int(dorm_cnt_arr.item())
            max_cb = float(cos_b_arr.item()) if n_coact > 0 else 0.0
            max_ca = float(cos_a_arr.item()) if n_coact > 0 else 0.0
            sum_ret = float(sum_ret_arr.item()) if n_s2_act > 0 else 0.0
            min_ret = float(min_ret_arr.item()) if n_s2_act > 0 else 1.0

            _update_dynamic_ortho_audit_record(
                audit_by_layer,
                int(layer),
                n_s2_act=n_s2_act,
                n_coact=n_coact,
                n_dorm=n_dorm,
                max_cb=max_cb,
                max_ca=max_ca,
                sum_ret=sum_ret,
                min_ret=min_ret,
            )
        return out

    d_t_arr = np.asarray(d_target)
    orig_dtype = d_t_arr.dtype
    d_t_f32 = np.asarray(d_t_arr, dtype=np.float32)
    d_r_f32 = np.asarray(d_ref, dtype=np.float32)

    n_t = np.sqrt(np.maximum(np.sum(d_t_f32 * d_t_f32, axis=-1, keepdims=True), 0.0))
    n_r = np.sqrt(np.maximum(np.sum(d_r_f32 * d_r_f32, axis=-1, keepdims=True), 0.0))
    ref_active = n_r > eps_f
    t_active = n_t > eps_f
    coactive = t_active & ref_active

    u_ref = np.where(ref_active, d_r_f32 / np.maximum(n_r, 1e-12), 0.0).astype(np.float32, copy=False)
    d1 = d_t_f32 - np.sum(d_t_f32 * u_ref, axis=-1, keepdims=True) * u_ref
    d2 = d1 - np.sum(d1 * u_ref, axis=-1, keepdims=True) * u_ref
    d_perp_f32 = np.where(ref_active, d2, d_t_f32).astype(np.float32, copy=False)
    out = np.where(ref_active, np.where(t_active, d2.astype(orig_dtype, copy=False), d_t_arr), d_t_arr)

    if audit_by_layer is not None and layer is not None:
        n_perp = np.where(
            ref_active,
            np.sqrt(np.maximum(np.sum(d_perp_f32 * d_perp_f32, axis=-1, keepdims=True), 0.0)),
            n_t,
        )
        t_act_1d = t_active[..., 0]
        r_dorm_1d = n_r[..., 0] <= eps_f
        co_1d = coactive[..., 0]
        dorm_1d = t_act_1d & r_dorm_1d

        n_s2_act = int(np.sum(t_act_1d))
        n_coact = int(np.sum(co_1d))
        n_dorm = int(np.sum(dorm_1d))

        if n_coact > 0:
            dot_b = np.abs(np.sum(d_t_f32 * d_r_f32, axis=-1))
            den_b = np.maximum(n_t[..., 0] * n_r[..., 0], 1e-20)
            max_cb = float(np.max(np.where(co_1d, dot_b / den_b, 0.0)))

            perp_pos_1d = co_1d & (n_perp[..., 0] > eps_f)
            dot_a = np.abs(np.sum(d_perp_f32 * d_r_f32, axis=-1))
            den_a = np.maximum(n_perp[..., 0] * n_r[..., 0], 1e-20)
            max_ca = float(np.max(np.where(perp_pos_1d, dot_a / den_a, 0.0)))
        else:
            max_cb = 0.0
            max_ca = 0.0

        if n_s2_act > 0:
            ret_raw = np.clip(n_perp[..., 0] / np.maximum(n_t[..., 0], 1e-12), 0.0, 1.0)
            sum_ret = float(np.sum(np.where(t_act_1d, ret_raw, 0.0)))
            min_ret = float(np.min(np.where(t_act_1d, ret_raw, 2.0)))
        else:
            sum_ret = 0.0
            min_ret = 1.0

        _update_dynamic_ortho_audit_record(
            audit_by_layer,
            int(layer),
            n_s2_act=n_s2_act,
            n_coact=n_coact,
            n_dorm=n_dorm,
            max_cb=max_cb,
            max_ca=max_ca,
            sum_ret=sum_ret,
            min_ret=min_ret,
        )
    return out


project_slot2_orthogonal_to_active_slot3 = project_out_active_delta_1d


def calibrate_slot2_natural_low_dose(
    s2_bank: Slot2CognitionBank,
    *,
    force: bool = False,
) -> Tuple[Slot2CognitionBank, bool]:
    """
    Non-mutating `#048` Natural Low-Dose Regression for Mode A (`dynamic_active_delta`):
      - Regresses legacy static-ortho compensated Mode A doses (`{15: 0.14, 20: 0.16, 22: 0.16}`
        or `metadata["dose_profile"] == "static_ortho_compensated"`, or when `force=True`) back
        to natural un-inflated `{15: 0.10, 20: 0.12, 22: 0.12}`.
      - Leaves custom / synthetic unit-test `alpha_by_layer` values untouched when `force=False`.
    Returns `(cloned_bank, recalibrated_bool)`.
    """
    if not isinstance(s2_bank, Slot2CognitionBank):
        raise TypeError(f"Expected Slot2CognitionBank, got {type(s2_bank).__name__}.")

    out = copy.deepcopy(s2_bank)
    is_compensated_profile = str(out.metadata.get("dose_profile") or "").strip().lower() == "static_ortho_compensated"
    is_legacy_inflated_mode_a = (
        out.layers == (15, 20, 22)
        and all(
            abs(float(out.alpha_by_layer.get(l_int, 0.0)) - target_a) < 1e-6
            for l_int, target_a in ((15, 0.14), (20, 0.16), (22, 0.16))
        )
    )
    if force or is_compensated_profile or is_legacy_inflated_mode_a:
        if out.layers == (15, 20, 22):
            out.alpha_by_layer = dict(NATURAL_MODE_A_ALPHA_BY_LAYER)
        else:
            out.alpha_by_layer = {
                int(l_int): (0.10 if idx == 0 else 0.12)
                for idx, l_int in enumerate(out.layers)
            }
        out.metadata["dose_profile"] = "natural_low_dose_048"
        return out, True

    return out, False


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


def validate_cohab_contract(contract: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Validate a v2.6 `cohab_contract` dict while maintaining 100% backward compatibility
    with legacy `#033` contracts (which omitted `ortho_strategy` / `dynamic_ortho_mode` /
    `parallel_clean_readout`).
    """
    if not isinstance(contract, Mapping):
        raise ValueError(f"cohab_contract must be a mapping, got {type(contract).__name__}.")

    mode = str(contract.get("cohab_mode") or "").strip().lower()
    if mode not in LEGAL_COHAB_MODES:
        raise ValueError(
            f"Unsupported cohab_contract.cohab_mode='{contract.get('cohab_mode')}'. "
            f"Expected one of {LEGAL_COHAB_MODES}."
        )

    raw_strat = contract.get("ortho_strategy")
    norm_strat: Optional[str] = None
    if raw_strat is not None:
        norm_strat = str(raw_strat).strip().lower()
        if norm_strat not in LEGAL_ORTHO_STRATEGIES:
            raise ValueError(
                f"Unsupported cohab_contract.ortho_strategy='{raw_strat}'. "
                f"Expected one of {LEGAL_ORTHO_STRATEGIES}."
            )

    raw_dyn = contract.get("dynamic_ortho_mode")
    norm_dyn: Optional[str] = None
    if raw_dyn is not None:
        norm_dyn = str(raw_dyn).strip().lower()
        if norm_dyn not in LEGAL_DYNAMIC_ORTHO_MODES:
            raise ValueError(
                f"Unsupported cohab_contract.dynamic_ortho_mode='{raw_dyn}'. "
                f"Expected one of {LEGAL_DYNAMIC_ORTHO_MODES}."
            )

    raw_order = contract.get("layer_order")
    norm_order: Optional[List[str]] = None
    if raw_order is not None:
        if isinstance(raw_order, (str, bytes)) or not isinstance(raw_order, Sequence):
            raise ValueError("cohab_contract.layer_order must be a sequence of slot names.")
        norm_order = [str(s).strip().lower() for s in raw_order]
        for s in norm_order:
            if s not in LEGAL_SLOT_NAMES:
                raise ValueError(
                    f"Unsupported slot '{s}' in cohab_contract.layer_order={raw_order}. "
                    f"Expected subset of {LEGAL_SLOT_NAMES}."
                )
        if "style" in norm_order and "slot3" in norm_order:
            if norm_order.index("style") > norm_order.index("slot3"):
                raise ValueError(
                    "Cartridge v2.6 cohab_contract requires 'style' strictly before 'slot3' "
                    f"(style_before_attitude), got layer_order={norm_order}."
                )

    raw_shared = contract.get("shared_layers")
    norm_shared: List[int] = []
    if raw_shared is not None:
        if isinstance(raw_shared, (str, bytes)) or not isinstance(raw_shared, Sequence):
            raise ValueError("cohab_contract.shared_layers must be a sequence of layer integers.")
        norm_shared = [int(x) for x in raw_shared]
    if mode == "mode_b" and norm_shared:
        raise ValueError(
            f"cohab_contract mode_b forbids non-empty shared_layers, got shared_layers={norm_shared}."
        )

    j_cap = contract.get("joint_max_delta_ratio")
    if j_cap is not None:
        jf = float(j_cap)
        if not (math.isfinite(jf) and jf > 0.0):
            raise ValueError(
                f"cohab_contract.joint_max_delta_ratio must be finite and > 0, got {j_cap}."
            )

    ej_cap = contract.get("early_joint_max_delta_ratio")
    if ej_cap is not None:
        ejf = float(ej_cap)
        if not (math.isfinite(ejf) and ejf > 0.0):
            raise ValueError(
                f"cohab_contract.early_joint_max_delta_ratio must be finite and > 0, got {ej_cap}."
            )

    res_sc = contract.get("slot3_res_scale")
    if res_sc is not None:
        rsf = float(res_sc)
        if not (math.isfinite(rsf) and rsf >= 0.0):
            raise ValueError(
                f"cohab_contract.slot3_res_scale must be finite and >= 0, got {res_sc}."
            )

    return {
        "valid": True,
        "cohab_mode": mode,
        "ortho_strategy": norm_strat,
        "dynamic_ortho_mode": norm_dyn,
        "shared_layers": norm_shared,
        "layer_order": norm_order if norm_order is not None else list(LEGAL_SLOT_NAMES),
    }


def apply_cohab_mode_to_banks(
    s2_bank: Union[Slot2CognitionBank, BookActivatorSlot2Bank],
    s3_bank: MultiLayerValueTreeBank,
    *,
    cohab_mode: str = "mode_a",
    ortho_strategy: str = "dynamic_active_delta",
    slot3_res_scale: float = 0.75,
    joint_max_delta_ratio: float = 0.18,
    early_joint_max_delta_ratio: float = 0.28,
    project_v_neg: bool = True,
    include_tap_a: bool = True,
) -> Tuple[Union[Slot2CognitionBank, BookActivatorSlot2Bank], MultiLayerValueTreeBank, Dict[str, Any]]:
    """
    Apply `#044/#048/#050 v2` cohabitation mode (`mode_a` or `mode_b`) to `(s2_bank, s3_bank)`:
      - `mode_a` with `ortho_strategy="dynamic_active_delta"` (default `#048`):
        preserves `100%` of Slot 2 `u_stance` & `v_neg` on disk, regresses legacy compensated
        doses via `calibrate_slot2_natural_low_dose`, scales Slot 3 by `slot3_res_scale`, and
        enables `parallel_clean_readout=True` + `dynamic_ortho_mode="active_delta"` at runtime.
      - `mode_a` with `ortho_strategy="static_union"`:
        opt-in legacy compile-time `orthogonalize_slot2_bank_against_slot3`.
      - `mode_b`: strictly asserts ZERO shared layers between Slot 2 and Slot 3 (e.g. `L15/18` vs `L20/22/24`).
    Returns `(s2_out, s3_out, cohab_contract_dict)`.
    """
    mode = str(cohab_mode or "mode_a").strip().lower()
    if mode not in LEGAL_COHAB_MODES:
        raise ValueError(f"Unsupported cohab_mode '{cohab_mode}'. Expected one of {LEGAL_COHAB_MODES}.")
    strat = str(ortho_strategy or "dynamic_active_delta").strip().lower()
    if strat not in LEGAL_ORTHO_STRATEGIES:
        raise ValueError(
            f"Unsupported ortho_strategy '{ortho_strategy}'. Expected one of {LEGAL_ORTHO_STRATEGIES}."
        )
    if s2_bank.d_model != s3_bank.d_model:
        raise ValueError(f"d_model mismatch: Slot 2={s2_bank.d_model} != Slot 3={s3_bank.d_model}.")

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
            "ortho_strategy": "none",
            "parallel_clean_readout": False,
            "dynamic_ortho_mode": "none",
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

    if strat == "static_union":
        if isinstance(s2_bank, BookActivatorSlot2Bank):
            raise TypeError(
                "BookActivatorSlot2Bank (Cartridge v2.7 zero-summary Slot 2) forbids legacy "
                "compile-time ortho_strategy='static_union'; use 'dynamic_active_delta' or 'none'."
            )
        s2_out, ortho_diag = orthogonalize_slot2_bank_against_slot3(
            s2_bank,
            s3_bank,
            project_v_neg=project_v_neg,
            include_tap_a=include_tap_a,
        )
        s3_out = scale_value_tree_bank_doses(s3_bank, res_scale=slot3_res_scale)
        contract = {
            "cohab_mode": "mode_a",
            "ortho_strategy": "static_union",
            "parallel_clean_readout": False,
            "dynamic_ortho_mode": "none",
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

    # Default #048/#055: dynamic_active_delta (or "none") — zero static amputation!
    # Do NOT run calibrate_slot2_natural_low_dose on BookActivatorSlot2Bank so its native
    # optimal L18/20/22 doses ({18: 0.14, 20: 0.16, 22: 0.16}) are preserved intact.
    if isinstance(s2_bank, BookActivatorSlot2Bank):
        s2_out: Union[Slot2CognitionBank, BookActivatorSlot2Bank] = copy.deepcopy(s2_bank)
        recal_applied = False
    else:
        s2_out, recal_applied = calibrate_slot2_natural_low_dose(s2_bank)
    s2_out.metadata["cohab_orthogonalized_against_slot3"] = False
    s2_out.metadata["cohab_ortho_strategy"] = strat
    s2_out.metadata["cohab_shared_layers"] = list(shared_layers)
    s3_out = scale_value_tree_bank_doses(s3_bank, res_scale=slot3_res_scale)
    dyn_mode = "active_delta" if strat == "dynamic_active_delta" else "none"
    contract = {
        "cohab_mode": "mode_a",
        "ortho_strategy": strat,
        "parallel_clean_readout": True,
        "dynamic_ortho_mode": dyn_mode,
        "slot2_layers": sorted(s2_layers),
        "slot3_layers": sorted(s3_layers),
        "shared_layers": shared_layers,
        "slot3_res_scale": float(slot3_res_scale),
        "ortho_diag": {
            "strategy": strat,
            "static_amputation": False,
            "shared_layers": list(shared_layers),
            "dormant_surviving_norm": 1.0,
            "natural_low_dose_recalibrated": bool(recal_applied),
        },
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
    parallel_clean_readout: bool = True,
    dynamic_ortho_mode: Optional[str] = "active_delta",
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
      - When `parallel_clean_readout=True` (default `#048`):
        `slot2` reads clean `h0`; `style` reads clean `h0` -> `h_after_style`;
        `slot3` reads `h_after_style` (clean `h0` on `L20/L22` where `style` is absent,
        and `style`-boosted `h` on `L24` per `style_before_attitude`, never polluted by `slot2`).
      - When `dynamic_ortho_mode` is `"active_delta"` or `"slot2_orth_to_slot3"`, runs
        `project_out_active_delta_1d` on co-active Slot 2 & Slot 3 deltas.
      - Applies per-position joint L2 norm ceiling (`joint_max_delta_ratio`, optionally
        relaxed to `early_joint_max_delta_ratio` strictly on Token-0 & lead decode window).
      - Preserves exact bit-for-bit `h0` on untouched / spliced tokens (`spliced_delta == 0.0`).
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

    if dynamic_ortho_mode is None:
        dyn_mode: Optional[str] = None
    else:
        raw_dm = str(dynamic_ortho_mode).strip().lower()
        if raw_dm not in LEGAL_DYNAMIC_ORTHO_MODES:
            raise ValueError(
                f"Unsupported dynamic_ortho_mode '{dynamic_ortho_mode}'. "
                f"Expected one of {LEGAL_DYNAMIC_ORTHO_MODES} or None."
            )
        dyn_mode = None if raw_dm == "none" else raw_dm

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
            chain_dict = dict(chain)

            def _mod(h: Any) -> Any:
                is_torch = _is_torch_tensor(h)
                is_mlx = _is_mlx_array(h) or hasattr(h, "_mx_shim")
                mx_mod = h._mx_shim if hasattr(h, "_mx_shim") else None
                orig_dtype = h.dtype
                squeeze_b = len(h.shape) == 2

                # Fast path: single modifier with no cap
                if len(chain) == 1 and not apply_cap:
                    return chain[0][1](h)

                h0 = h
                deltas_by_slot: Dict[str, Any] = {}

                if parallel_clean_readout:
                    if "slot2" in chain_dict:
                        out_s2 = chain_dict["slot2"](h0)
                        deltas_by_slot["slot2"] = out_s2 - h0
                    if "style" in chain_dict:
                        h_after_style = chain_dict["style"](h0)
                        deltas_by_slot["style"] = h_after_style - h0
                    else:
                        h_after_style = h0
                    if "slot3" in chain_dict:
                        out_s3 = chain_dict["slot3"](h_after_style)
                        deltas_by_slot["slot3"] = out_s3 - h_after_style
                else:
                    h_cur = h0
                    for slot_name, fn in chain:
                        h_next = fn(h_cur)
                        deltas_by_slot[slot_name] = h_next - h_cur
                        h_cur = h_next

                # Runtime 1D active_delta dynamic on-demand orthogonalization (#048)
                if (
                    dyn_mode in ("active_delta", "slot2_orth_to_slot3")
                    and "slot2" in deltas_by_slot
                    and "slot3" in deltas_by_slot
                ):
                    deltas_by_slot["slot2"] = project_out_active_delta_1d(
                        deltas_by_slot["slot2"],
                        deltas_by_slot["slot3"],
                        layer=target_l,
                        audit_by_layer=dynamic_ortho_audit_by_layer,
                    )

                # Combine slot deltas in float32 and preserve exact h0 where final_d_norm == 0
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
                    out = torch.where(final_d_norm > 0.0, (h0_f32 + delta_total).to(dtype=orig_dtype), h0)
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
                    out = mx.where(final_d_norm > 0.0, (h0_f32 + delta_total).astype(orig_dtype), h0)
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
                    out = np.where(
                        final_d_norm > 0.0,
                        (h0_f32 + delta_total).astype(orig_dtype, copy=False),
                        np.asarray(h0),
                    )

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
    """Aggregate per-layer 1D `active_delta` dynamic orthogonalization telemetry (stripping private `_*` keys)."""
    per_layer: Dict[str, Dict[str, Any]] = {}
    total_calls = 0
    total_s2_act = 0
    total_coact = 0
    total_dorm = 0
    max_cos_b = 0.0
    max_cos_a = 0.0
    min_ret = 1.0
    sum_ret = 0.0
    cnt_ret = 0

    for k, v in sorted(dynamic_ortho_audit_by_layer.items(), key=lambda kv: int(kv[0])):
        clean_v = { str(fk): fv for fk, fv in v.items() if not str(fk).startswith("_") }
        per_layer[str(int(k))] = clean_v
        total_calls += int(v.get("calls", 0))
        s2_a = int(v.get("s2_active_tokens", 0))
        co_a = int(v.get("coactive_tokens", 0))
        dm_a = int(v.get("dormant_s3_tokens", 0))
        total_s2_act += s2_a
        total_coact += co_a
        total_dorm += dm_a
        max_cos_b = max(max_cos_b, float(v.get("max_abs_cos_before", 0.0)))
        max_cos_a = max(max_cos_a, float(v.get("max_abs_cos_after", 0.0)))
        if s2_a > 0:
            min_ret = min(min_ret, float(v.get("min_retention_ratio", 1.0)))
        if "_count_retention" in v and int(v["_count_retention"]) > 0:
            sum_ret += float(v.get("_sum_retention", 0.0))
            cnt_ret += int(v["_count_retention"])
        elif s2_a > 0:
            sum_ret += float(v.get("mean_retention_ratio", 1.0)) * s2_a
            cnt_ret += s2_a

    mean_ret = (sum_ret / float(cnt_ret)) if cnt_ret > 0 else 1.0
    return {
        "total_calls": total_calls,
        "s2_active_tokens": total_s2_act,
        "coactive_tokens": total_coact,
        "dormant_s3_tokens": total_dorm,
        "max_abs_cos_before": max_cos_b,
        "max_abs_cos_after": max_cos_a,
        "min_retention_ratio": min_ret if total_s2_act > 0 else 1.0,
        "mean_retention_ratio": mean_ret,
        "per_layer": per_layer,
    }


__all__ = [
    "LEGAL_COHAB_MODES",
    "LEGAL_DYNAMIC_ORTHO_MODES",
    "LEGAL_ORTHO_STRATEGIES",
    "LEGAL_SLOT_NAMES",
    "NATURAL_MODE_A_ALPHA_BY_LAYER",
    "apply_cohab_mode_to_banks",
    "calibrate_slot2_natural_low_dose",
    "compose_decoupled_multi_slot_hooks",
    "extract_slot3_layer_basis",
    "orthogonalize_slot2_bank_against_slot3",
    "project_out_active_delta_1d",
    "project_slot2_orthogonal_to_active_slot3",
    "scale_value_tree_bank_doses",
    "summarize_dynamic_ortho_audit",
    "summarize_joint_delta_audit",
    "validate_cohab_contract",
]
