from typing import Dict, Tuple

import numpy as np

from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    STEER_LIMIT,
    WHEEL_ORDER,
    ToRwheelsimSeqScanEnv,
    huber_loss,
    wrap_to_pi,
)


class ToRwheelsimModeRefineEnv(ToRwheelsimSeqScanEnv):
    """Mode-first reward with consistency-as-constraint and single-wheel dominance penalties."""

    def _mode2_coordination_metrics(self, steer_angles: np.ndarray, speeds: np.ndarray) -> Dict[str, float]:
        g12 = wrap_to_pi(0.5 * (steer_angles[0] + steer_angles[1]))
        g34 = wrap_to_pi(0.5 * (steer_angles[2] + steer_angles[3]))
        d1 = wrap_to_pi(steer_angles[0] - g12)
        d2 = wrap_to_pi(steer_angles[1] - g12)
        d3 = wrap_to_pi(steer_angles[2] - g34)
        d4 = wrap_to_pi(steer_angles[3] - g34)
        dev = np.array([d1, d2, d3, d4], dtype=np.float32)

        c12 = np.cos(steer_angles[0] - steer_angles[1])
        c34 = np.cos(steer_angles[2] - steer_angles[3])
        opposite = -np.cos(wrap_to_pi(g12 - g34))
        sp12 = float((speeds[0] - speeds[1]) ** 2)
        sp34 = float((speeds[2] - speeds[3]) ** 2)

        rad20 = max(np.deg2rad(20.0), 1e-6)
        rad25 = max(np.deg2rad(25.0), 1e-6)
        group_dev_pen = float(np.mean((dev / rad20) ** 2))
        max_single_dev_pen = float((np.max(np.abs(dev)) / rad25) ** 2)

        front_mean = 0.5 * (abs(steer_angles[0]) + abs(steer_angles[3]))
        rear_mean = 0.5 * (abs(steer_angles[1]) + abs(steer_angles[2]))
        front_rear_balance_pen = float(((front_mean - rear_mean) / rad20) ** 2)

        return {
            "c12": float(c12),
            "c34": float(c34),
            "opposite": float(opposite),
            "sp12": sp12,
            "sp34": sp34,
            "group_dev_pen": group_dev_pen,
            "max_single_dev_pen": max_single_dev_pen,
            "front_rear_balance_pen": front_rear_balance_pen,
        }

    def _mode2_score_from_metrics(self, metrics: Dict[str, float]) -> float:
        return float(
            1.0 * metrics["c12"]
            + 1.0 * metrics["c34"]
            + 1.4 * metrics["opposite"]
            - 0.7 * (metrics["sp12"] + metrics["sp34"])
            - 0.10 * metrics["group_dev_pen"]
            - 0.08 * metrics["max_single_dev_pen"]
            - 0.05 * metrics["front_rear_balance_pen"]
        )

    def _mode_proto_2(self, steer_angles: np.ndarray, speeds: np.ndarray) -> float:
        metrics = self._mode2_coordination_metrics(steer_angles, speeds)
        return self._mode2_score_from_metrics(metrics)

    def _compute_reward(
        self,
        action_seq: np.ndarray,
        action_exec: np.ndarray,
        *,
        update_cache: bool = True,
    ) -> Tuple[float, Dict[str, float]]:
        geom = self._task_geometry()
        bx = geom["bx"]
        by = geom["by"]
        pos_err = float(geom["ref_pos_err"])
        vel_err = float(geom["ref_vel_err"])
        yaw_err = float(abs(wrap_to_pi(self.robot.state[2] - geom["yaw_face"])))

        # Keep the original mode-first task structure in the first refinement round.
        w_pos = 8.5
        w_vel = 1.2
        w_yaw_huber = 6.2
        w_yaw_cos = 3.4
        w_prog_pos = 1.2
        w_prog_vel = 0.4
        w_prog_yaw = 3.5
        r_pos = -w_pos * huber_loss(pos_err, delta=0.30)
        r_vel = -w_vel * huber_loss(vel_err, delta=0.20)
        r_yaw = (
            -w_yaw_huber * huber_loss(yaw_err, delta=0.08)
            -w_yaw_cos * (1.0 - np.cos(yaw_err))
        )
        r_prog = (
            w_prog_pos * (self._prev_ref_pos_err - pos_err)
            + w_prog_vel * (self._prev_ref_vel_err - vel_err)
            + w_prog_yaw * (abs(self._prev_yaw_err) - abs(yaw_err))
        )
        r_task = r_pos + r_vel + r_yaw + r_prog

        steer_angles = np.array([self.robot._steer[n] for n in WHEEL_ORDER], dtype=np.float32)
        speeds = np.array(
            [self.robot._speed[n] / max(self.robot.v_wheel_max, 1e-6) for n in WHEEL_ORDER],
            dtype=np.float32,
        )
        steer_vecs = np.stack([np.cos(steer_angles), np.sin(steer_angles)], axis=1)
        a1, a2, a3, a4, tangent = self._mode_gating()
        mode_norm = max(a1 + a2, 1e-6)
        a1 = a1 / mode_norm
        a2 = a2 / mode_norm
        m1 = self._mode_proto_1(tangent, steer_vecs, speeds)
        mode2_metrics = self._mode2_coordination_metrics(steer_angles, speeds)
        m2 = self._mode2_score_from_metrics(mode2_metrics)
        mode_raw = float(a1 * m1 + a2 * m2)
        tangent_angle = float(np.arctan2(tangent[1], tangent[0]))
        straight_focus = float(np.clip(a1, 0.0, 1.0))
        straight_speed_var = float(np.mean((speeds - np.mean(speeds)) ** 2))
        straight_steer_align = float(np.mean(np.cos(wrap_to_pi(steer_angles - tangent_angle))))
        straight_steer_spread = float(
            np.mean(wrap_to_pi(steer_angles - np.mean(steer_angles)) ** 2)
        )
        self._last_mode_alpha_1 = a1
        self._last_mode_alpha_2 = a2

        slip, _, sideslip, margins = self._compute_wheel_metrics()
        near_penalty = float(np.sum(np.square(np.clip(0.2 - margins, 0.0, None))))
        margin_min = float(np.min(margins))
        slip_rms = float(np.sqrt(np.mean(slip**2)))

        thr = 1.0 - self._safety_margin_ratio
        outward_penalty = 0.0
        for i, name in enumerate(WHEEL_ORDER):
            steer = self.robot._steer[name]
            if abs(steer) > thr * STEER_LIMIT:
                dsteer = float(action_exec[2 * i])
                if steer * dsteer > 0.0:
                    outward_penalty += abs(dsteer) / max(self.robot.steer_rate_max, 1e-6)

        flip_penalty = float(self.robot.last_flip_count)

        cur_sign = np.array([np.sign(self.robot._speed[n]) for n in WHEEL_ORDER], dtype=np.float32)
        sign_changed = (cur_sign != 0.0) & (self._prev_speed_sign != 0.0) & (cur_sign != self._prev_speed_sign)
        reverse_penalty = float(np.sum(sign_changed.astype(np.float32)))

        side_penalty = float(sideslip**2 + 0.5 * np.mean(slip**2))

        # Keep the original loose coupling in round 1, only refine the quality constraints.
        task_gate_pos = float(np.clip(1.0 - pos_err / 0.30, 0.0, 1.0))
        task_gate_yaw = float(np.clip(1.0 - yaw_err / 0.18, 0.0, 1.0))
        task_gate = float(0.15 + 0.85 * task_gate_pos * task_gate_yaw)

        safety_gate_margin = float(np.clip((margin_min - 0.08) / 0.32, 0.0, 1.0))
        safety_gate_slip = float(np.clip(1.0 - slip_rms / 0.35, 0.0, 1.0))
        safety_gate_flip = float(1.0 / (1.0 + flip_penalty))
        safety_gate = float(0.20 + 0.80 * safety_gate_margin * safety_gate_slip * safety_gate_flip)

        steer_usage = float(np.mean(np.abs(steer_angles) / max(STEER_LIMIT, 1e-6)))
        steer_rate_usage = float(
            np.mean(np.abs(action_exec[0::2]) / max(self.robot.steer_rate_max, 1e-6))
        )
        mode_motion_penalty = float(
            0.70 * steer_usage**2
            + 0.55 * steer_rate_usage**2
            + 0.35 * outward_penalty
            + 0.45 * flip_penalty
            + 0.30 * slip_rms**2
        )

        # Round 1 refinement:
        # 1) straight consistency is a constraint, not a bonus
        # 2) explicitly penalize single-wheel dominance in the executed command
        straight_speed_pen = float(straight_focus * straight_speed_var)
        straight_steer_pen = float(
            straight_focus * straight_steer_spread / max(np.deg2rad(20.0) ** 2, 1e-6)
        )
        straight_align_pen = float(straight_focus * max(0.0, 0.96 - straight_steer_align))

        steer_cmd_mag = np.abs(action_exec[0::2]) / max(self.robot.steer_rate_max, 1e-6)
        wheel_acc_cmd_mag = np.abs(action_exec[1::2]) / max(self.robot.wheel_acc_max, 1e-6)
        steer_share_max = float(np.max(steer_cmd_mag) / max(np.sum(steer_cmd_mag), 1e-6))
        wheel_acc_share_max = float(np.max(wheel_acc_cmd_mag) / max(np.sum(wheel_acc_cmd_mag), 1e-6))
        single_wheel_steer_dom_pen = float(max(0.0, steer_share_max - 0.46) ** 2)
        single_wheel_acc_dom_pen = float(max(0.0, wheel_acc_share_max - 0.46) ** 2)

        r_mode = 0.28 * task_gate * safety_gate * mode_raw - 0.10 * mode_motion_penalty

        r_safe = (
            -0.45 * near_penalty
            -0.25 * outward_penalty
            -0.6 * flip_penalty
            -0.05 * reverse_penalty
            -0.12 * side_penalty
            -0.10 * straight_speed_pen
            -0.08 * straight_steer_pen
            -0.04 * straight_align_pen
            -0.30 * single_wheel_steer_dom_pen
            -0.24 * single_wheel_acc_dom_pen
        )

        act_norm = np.array(
            [
                self.robot.steer_rate_max,
                self.robot.wheel_acc_max,
                self.robot.steer_rate_max,
                self.robot.wheel_acc_max,
                self.robot.steer_rate_max,
                self.robot.wheel_acc_max,
                self.robot.steer_rate_max,
                self.robot.wheel_acc_max,
            ],
            dtype=np.float32,
        )
        a0n = action_exec / np.maximum(act_norm, 1e-6)
        mag_pen = float(np.sum(a0n**2))

        da = (action_exec - self._last_exec_action) / np.maximum(act_norm, 1e-6)
        delta_pen = float(np.sum(da**2))

        seq_pen = 0.0
        for k in range(self.action_horizon - 1):
            ak = action_seq[k] / np.maximum(act_norm, 1e-6)
            ak1 = action_seq[k + 1] / np.maximum(act_norm, 1e-6)
            seq_pen += float(np.sum((ak1 - ak) ** 2))

        w_body = float(self.robot.w_body)
        yaw_acc = (w_body - self._prev_w_body) / max(self.dt, 1e-6)
        yaw_smooth_pen = float((w_body / max(self.w_max, 1e-6)) ** 2 + 0.2 * yaw_acc**2)

        r_smooth = -0.012 * mag_pen - 0.015 * delta_pen - 0.008 * seq_pen - 0.004 * yaw_smooth_pen

        total = r_task + r_mode + r_safe + r_smooth
        terms = {
            "reward_task": float(r_task),
            "reward_pos": float(r_pos),
            "reward_vel": float(r_vel),
            "reward_yaw": float(r_yaw),
            "reward_progress": float(r_prog),
            "reward_mode": float(r_mode),
            "reward_safe": float(r_safe),
            "reward_smooth": float(r_smooth),
            "mode_raw": float(mode_raw),
            "straight_focus": float(straight_focus),
            "straight_speed_var": float(straight_speed_var),
            "straight_steer_align": float(straight_steer_align),
            "straight_steer_spread": float(straight_steer_spread),
            "straight_consistency": float(
                -(0.10 * straight_speed_pen + 0.08 * straight_steer_pen + 0.04 * straight_align_pen)
            ),
            "straight_speed_pen": float(straight_speed_pen),
            "straight_steer_pen": float(straight_steer_pen),
            "straight_align_pen": float(straight_align_pen),
            "single_wheel_steer_dom_pen": float(single_wheel_steer_dom_pen),
            "single_wheel_acc_dom_pen": float(single_wheel_acc_dom_pen),
            "steer_share_max": float(steer_share_max),
            "wheel_acc_share_max": float(wheel_acc_share_max),
            "mode_task_gate": float(task_gate),
            "mode_safety_gate": float(safety_gate),
            "mode_motion_penalty": float(mode_motion_penalty),
            "flip_count": float(self.robot.last_flip_count),
            "min_margin": float(margin_min),
            "ref_pos_error": float(pos_err),
            "ref_vel_error": float(vel_err),
            "pos_error": float(pos_err),
            "yaw_error": float(yaw_err),
            "mode_alpha_1": float(a1),
            "mode_alpha_2": float(a2),
            "mode2_group_dev_pen": float(mode2_metrics["group_dev_pen"]),
            "mode2_max_single_dev_pen": float(mode2_metrics["max_single_dev_pen"]),
            "mode2_front_rear_balance_pen": float(mode2_metrics["front_rear_balance_pen"]),
            "target_x": float(bx),
            "target_y": float(by),
        }

        if update_cache:
            self._prev_ref_pos_err = pos_err
            self._prev_ref_vel_err = vel_err
            self._prev_yaw_err = yaw_err
            self._yaw_ref_prev = float(geom["yaw_face"])
            self._last_exec_action = action_exec.copy()
            self._prev_speed_sign = cur_sign
            self._prev_w_body = w_body
            self._flip_total += int(self.robot.last_flip_count)
        return float(total), terms


def env_creator(**kwargs):
    return ToRwheelsimModeRefineEnv(**kwargs)
