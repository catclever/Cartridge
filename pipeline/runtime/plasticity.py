"""
Cross-Turn Dynamic Threshold Plasticity & Sensitization Controllers (`pipeline/runtime/plasticity.py`).

Extracted from `pipeline/backends/base.py`:
  - `DynamicThresholdPlasticityController`: False Free Will v2 cross-turn threshold sensitization
    (`theta_t = theta_base - s_t * sensitivity_G`).
  - `LegacyWaterLevelController`: v1 pure-`c_t` water-level ablation baseline.

Afterglow Extension Note (Chassis Engine #2):
  Under the Cartridge v2.3「Two-Engine Chassis × Four-Slot」charter, `DynamicThresholdPlasticityController`
  serves as the single-channel warmth baseline that will be upgraded to the universal `Afterglow`
  multi-channel emotional inertia state machine (`invoker #015`). Planned `Afterglow` extensions:
    1. Multi-channel fast/slow dual-timescale state vector `s_t` (`theta_t = theta_base - s_t · G`)
       supporting parallel emotional channels (`warmth`, `grief`, `resolve`, etc.) driven by
       Slot 3 `Attitude` / Slot 4 `Concepts` `afterglow_impulse` signals.
    2. Opposing-channel lateral inhibition / annealing so resolved conflicts cool cleanly across turns.
    3. Closed-loop anti-self-excitation guard preventing model outputs from re-triggering own `s_t` spikes.
"""

from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from pipeline.runtime.slices import LayerSaeSlice


class DynamicThresholdPlasticityController:
    """
    False Free Will v2 Cross-Turn Dynamic Threshold Sensitization Controller (`theta_t`).

    Maintains a bounded scalar warmth state `s_t in [0.0, 1.0]` that lowers SAE gating thresholds:
        `theta_t = theta_base - s_t * sensitivity_G`
    enabling subconscious post-amnesia behavioral warmth without global residual bias or `c_t` inflation.

    Extension Seam (`Afterglow` Chassis Engine):
      Future `Afterglow` multi-channel controllers may extend or wrap this interface while keeping
      `s_t`, `gamma`, `auto_trigger`, `effective_theta(...)`, `observe_and_update(...)`, and `reset()`
      backward-compatible for legacy v2.1/v2.2 cartridges.
    """

    def __init__(
        self,
        s_0: float = 0.0,
        gamma: float = 0.70,
        auto_trigger: bool = True,
        trigger_threshold: float = 0.15,
        shock_gain: float = 1.5,
        min_epsilon: float = 1e-4,
    ):
        self.gamma = gamma
        self.s_t: float = float(np.clip(float(s_0), 0.0, 1.0))
        self.auto_trigger: bool = bool(auto_trigger)
        self.trigger_threshold: float = float(trigger_threshold)
        self.shock_gain: float = float(shock_gain)
        self.min_epsilon: float = float(min_epsilon)
        self.last_resonance_score: float = 0.0

    @property
    def gamma(self) -> float:
        return self._gamma

    @gamma.setter
    def gamma(self, value: float) -> None:
        g = float(value)
        if not (0.0 < g < 1.0):
            raise ValueError(f"gamma must strictly satisfy 0.0 < gamma < 1.0, got {value}.")
        self._gamma = g

    def set_warmth(self, s: float) -> float:
        self.s_t = float(np.clip(float(s), 0.0, 1.0))
        return self.s_t

    def apply_shock(self, delta_s: float = 1.0) -> float:
        self.s_t = float(np.clip(self.s_t + float(delta_s), 0.0, 1.0))
        return self.s_t

    def step_decay(self, steps: int = 1) -> float:
        n_steps = int(steps)
        if n_steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}.")
        if n_steps == 0:
            return self.s_t
        self.s_t = float(self.s_t * (self._gamma ** n_steps))
        if self.s_t < self.min_epsilon:
            self.s_t = 0.0
        return self.s_t

    def reset(self) -> None:
        self.s_t = 0.0
        self.last_resonance_score = 0.0

    def effective_theta(
        self,
        theta_base: np.ndarray,
        sensitivity_G: Optional[np.ndarray],
    ) -> np.ndarray:
        theta_arr = np.asarray(theta_base, dtype=np.float32)
        if sensitivity_G is not None and self.s_t > 0.0:
            g_arr = np.asarray(sensitivity_G, dtype=np.float32).reshape(theta_arr.shape)
            return (theta_arr - float(self.s_t) * g_arr).astype(np.float32)
        return theta_arr.copy()

    def score_prompt_resonance(
        self,
        hidden_states: np.ndarray,
        slices: Sequence["LayerSaeSlice"],
    ) -> float:
        """
        Score endogenous prompt resonance against base unshifted positive SAE features on non-sink tokens.

        Computes per-token top-k (`k = max(1, M_pos // 4)`) mean relative intensity (`pre / max(c_base, 0.25)`
        when `pre > theta_pos` and `pre > 0`) and combines 85th-percentile and max token response (`0.25 * q85 + 0.75 * max`)
        so concrete episodic mentions in multi-token prompts strongly register (`>= 0.3-1.0`) while unrelated
        neutral prompts remain near `0.0` (`< trigger_threshold`).
        """
        if not slices:
            return 0.0
        h_arr = np.asarray(hidden_states, dtype=np.float32)
        if h_arr.size == 0 or h_arr.ndim < 2:
            return 0.0
        h_2d = h_arr.reshape(-1, h_arr.shape[-1])
        if h_2d.shape[0] == 0:
            return 0.0

        best_resonance = 0.0
        for sl in slices:
            if sl.W_enc_pos.ndim != 2 or sl.W_enc_pos.shape[0] <= 0:
                continue
            m_pos = int(sl.W_enc_pos.shape[0])
            pre = h_2d @ sl.W_enc_pos.T + sl.b_enc_pos
            active = (pre > sl.theta_pos) & (pre > 0.0)
            denom = np.maximum(sl.target_levels_pos, 0.25)
            rel = np.where(active, np.maximum(pre, 0.0) / denom, 0.0)

            k = max(1, m_pos // 4)
            if k >= m_pos:
                tok_scores = np.mean(rel, axis=-1)
            else:
                top_vals = np.partition(rel, m_pos - k, axis=-1)[:, -k:]
                tok_scores = np.mean(top_vals, axis=-1)

            q85_tok = float(np.quantile(tok_scores, 0.85))
            max_tok = float(np.max(tok_scores))
            sl_res = 0.25 * q85_tok + 0.75 * max_tok
            if sl_res > best_resonance:
                best_resonance = sl_res

        return float(best_resonance)

    def observe_and_update(
        self,
        resonance_score: float,
        decay_first: bool = True,
    ) -> float:
        res = float(resonance_score)
        self.last_resonance_score = res
        if decay_first:
            self.step_decay(1)
        if self.auto_trigger and res > self.trigger_threshold:
            delta = self.shock_gain * (res - self.trigger_threshold)
            self.s_t = float(np.clip(self.s_t + delta, 0.0, 1.0))
        return self.s_t


class LegacyWaterLevelController:
    """
    False Free Will v1 Pure-`c_t` Water-Level Baseline Controller (for ablation/comparison).

    Inflates target feature levels `c_t = c_base + eta * delta_c` while keeping gating thresholds fixed
    at `theta_base` (which fails on neutral inputs whenever `pre < theta_base - band_width`).
    """

    def __init__(
        self,
        c_base: Sequence[float],
        delta_c: Optional[Sequence[float]] = None,
        gamma: float = 0.70,
    ):
        g = float(gamma)
        if not (0.0 < g < 1.0):
            raise ValueError(f"gamma must strictly satisfy 0.0 < gamma < 1.0, got {gamma}.")
        self.gamma: float = g
        self.c_base: np.ndarray = np.ascontiguousarray(c_base, dtype=np.float32).reshape(-1)
        if delta_c is not None:
            dc = np.ascontiguousarray(delta_c, dtype=np.float32).reshape(-1)
            if dc.shape != self.c_base.shape:
                raise ValueError(
                    f"delta_c shape {dc.shape} must match c_base shape {self.c_base.shape}."
                )
            self.delta_c: np.ndarray = dc
        else:
            self.delta_c = np.maximum(self.c_base, 0.5).astype(np.float32)
        self.c_t: np.ndarray = self.c_base.copy()

    def apply_shock(self, eta: float = 2.0) -> np.ndarray:
        self.c_t = (self.c_t + float(eta) * self.delta_c).astype(np.float32)
        return self.c_t.copy()

    def step_decay(self, steps: int = 1) -> np.ndarray:
        n_steps = int(steps)
        if n_steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}.")
        if n_steps == 0:
            return self.c_t.copy()
        diff = (self.gamma ** n_steps) * (self.c_t - self.c_base)
        if float(np.linalg.norm(diff)) < 1e-4:
            self.c_t = self.c_base.copy()
        else:
            self.c_t = (self.c_base + diff).astype(np.float32)
        return self.c_t.copy()

    def distance_from_base(self) -> float:
        return float(
            np.linalg.norm(self.c_t.astype(np.float64) - self.c_base.astype(np.float64), ord=2)
        )

    def reset(self) -> None:
        self.c_t = self.c_base.copy()


__all__ = [
    "DynamicThresholdPlasticityController",
    "LegacyWaterLevelController",
]
