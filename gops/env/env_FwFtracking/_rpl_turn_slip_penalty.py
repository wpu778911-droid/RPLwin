from typing import Dict, Tuple

import numpy as np

from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    ToRwheelsimSeqScanEnv,
    smoothstep,
)


class TurnSlipPenaltyEnv(ToRwheelsimSeqScanEnv):
    """RPL FWT env variant with a turn-focused wheel slip penalty."""

    def __init__(
        self,
        *,
        turn_slip_weight: float = 1.4,
        turn_slip_limit: float = 0.30,
        turn_slip_peak_limit: float = 0.65,
        turn_slip_peak_weight: float = 0.40,
        turn_slip_alpha2_low: float = 0.20,
        turn_slip_alpha2_high: float = 0.70,
        **kwargs,
    ):
        self.turn_slip_weight = float(turn_slip_weight)
        self.turn_slip_limit = float(turn_slip_limit)
        self.turn_slip_peak_limit = float(turn_slip_peak_limit)
        self.turn_slip_peak_weight = float(turn_slip_peak_weight)
        self.turn_slip_alpha2_low = float(turn_slip_alpha2_low)
        self.turn_slip_alpha2_high = float(turn_slip_alpha2_high)
        super().__init__(**kwargs)

    def _compute_reward(
        self,
        action_seq: np.ndarray,
        action_exec: np.ndarray,
        *,
        update_cache: bool = True,
    ) -> Tuple[float, Dict[str, float]]:
        total, terms = super()._compute_reward(
            action_seq, action_exec, update_cache=update_cache
        )

        slip, _, sideslip, _ = self._compute_wheel_metrics()
        slip_abs = np.abs(slip)
        slip_rms = float(np.sqrt(np.mean(np.square(slip))))
        slip_peak = float(np.max(slip_abs))

        slip_excess = np.clip(slip_abs - self.turn_slip_limit, 0.0, None)
        slip_excess_rms = float(np.sqrt(np.mean(np.square(slip_excess))))
        slip_peak_excess = float(max(slip_peak - self.turn_slip_peak_limit, 0.0))

        mode_alpha_2 = float(terms.get("mode_alpha_2", self._last_mode_alpha_2))
        turn_focus = float(
            smoothstep(mode_alpha_2, self.turn_slip_alpha2_low, self.turn_slip_alpha2_high)
        )
        penalty_core = (
            slip_excess_rms**2
            + self.turn_slip_peak_weight * slip_peak_excess**2
        )
        turn_slip_penalty = float(self.turn_slip_weight * turn_focus * penalty_core)

        total = float(total - turn_slip_penalty)
        terms["reward_safe"] = float(terms.get("reward_safe", 0.0) - turn_slip_penalty)
        terms["turn_slip_penalty"] = turn_slip_penalty
        terms["turn_slip_focus"] = turn_focus
        terms["turn_slip_rms"] = slip_rms
        terms["turn_slip_peak"] = slip_peak
        terms["turn_slip_excess_rms"] = slip_excess_rms
        terms["turn_slip_peak_excess"] = slip_peak_excess
        terms["turn_sideslip"] = float(sideslip)
        return total, terms
