"""Render a saved swerve tracking timeseries through MuJoCo.

This script replays the state columns saved by the GOPS MuJoCo evaluators.
It does not rerun a policy; it sets the MuJoCo model state frame by frame and
writes an MP4 from the offscreen renderer.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np


WHEEL_ORDER = ("FR", "RR", "RL", "FL")
STEER_JOINT = {"FR": "steer_fr", "RR": "steer_rr", "RL": "steer_rl", "FL": "steer_fl"}
DRIVE_JOINT = {"FR": "drive_fr", "RR": "drive_rr", "RL": "drive_rl", "FL": "drive_fl"}


def _read_rows(csv_path: Path) -> list[dict[str, float]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return [{key: float(value) for key, value in row.items()} for row in reader]


def _joint_qpos_addr(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(f"Missing MuJoCo joint: {name}")
    return int(model.jnt_qposadr[jid])


def _joint_dof_addr(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(f"Missing MuJoCo joint: {name}")
    return int(model.jnt_dofadr[jid])


def _mocap_id(model: mujoco.MjModel, body_name: str) -> int | None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return None
    mocap_id = int(model.body_mocapid[body_id])
    return mocap_id if mocap_id >= 0 else None


def _polyline_points(xs: np.ndarray, ys: np.ndarray, width: int, height: int, margin: int) -> np.ndarray:
    span_x = float(max(np.max(xs) - np.min(xs), 1e-6))
    span_y = float(max(np.max(ys) - np.min(ys), 1e-6))
    scale = min((width - 2 * margin) / span_x, (height - 2 * margin) / span_y)
    cx = 0.5 * float(np.max(xs) + np.min(xs))
    cy = 0.5 * float(np.max(ys) + np.min(ys))
    px = width * 0.5 + (xs - cx) * scale
    py = height * 0.5 - (ys - cy) * scale
    return np.column_stack([px, py]).astype(np.int32)


def _draw_disc(frame: np.ndarray, x: int, y: int, radius: int, color: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    x0 = max(0, x - radius)
    x1 = min(w - 1, x + radius)
    y0 = max(0, y - radius)
    y1 = min(h - 1, y + radius)
    if x0 > x1 or y0 > y1:
        return
    yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    frame[y0 : y1 + 1, x0 : x1 + 1][mask] = color


def _draw_line(frame: np.ndarray, p0: np.ndarray, p1: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    x0, y0 = int(p0[0]), int(p0[1])
    x1, y1 = int(p1[0]), int(p1[1])
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for i in range(steps + 1):
        t = i / steps
        x = int(round(x0 + (x1 - x0) * t))
        y = int(round(y0 + (y1 - y0) * t))
        _draw_disc(frame, x, y, thickness, color)


def _draw_inset(
    frame: np.ndarray,
    actual_xy: np.ndarray,
    ref_xy: np.ndarray,
    index: int,
    inset_size: int = 210,
    margin: int = 18,
) -> None:
    h, w = frame.shape[:2]
    x0 = w - inset_size - margin
    y0 = h - inset_size - margin
    inset = frame[y0 : y0 + inset_size, x0 : x0 + inset_size]
    inset[:] = (0.82 * inset + 0.18 * np.array([255, 255, 255], dtype=np.float32)).astype(np.uint8)
    inset[0:2, :, :] = 35
    inset[-2:, :, :] = 35
    inset[:, 0:2, :] = 35
    inset[:, -2:, :] = 35

    xs = np.concatenate([actual_xy[:, 0], ref_xy[:, 0]])
    ys = np.concatenate([actual_xy[:, 1], ref_xy[:, 1]])
    ref_pts = _polyline_points(xs=ref_xy[:, 0], ys=ref_xy[:, 1], width=inset_size, height=inset_size, margin=16)
    act_pts = _polyline_points(xs=actual_xy[:, 0], ys=actual_xy[:, 1], width=inset_size, height=inset_size, margin=16)
    # The two polylines must use the same transform; recompute manually from the combined extent.
    pts_all = _polyline_points(xs=xs, ys=ys, width=inset_size, height=inset_size, margin=16)
    ref_pts = pts_all[len(actual_xy) :]
    act_pts = pts_all[: len(actual_xy)]

    for a, b in zip(ref_pts[:-1], ref_pts[1:]):
        _draw_line(inset, a, b, (40, 110, 225), 1)
    for a, b in zip(act_pts[:index], act_pts[1 : index + 1]):
        _draw_line(inset, a, b, (230, 75, 55), 2)
    _draw_disc(inset, int(act_pts[index, 0]), int(act_pts[index, 1]), 5, (240, 30, 20))


def _set_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    row: dict[str, float],
    qpos_addr: dict[str, int],
    qvel_addr: dict[str, int],
    drive_angles: dict[str, float],
    dt: float,
    yaw_rate: float,
    wheel_radius: float,
    target_mocap: int | None,
    ref_mocap: int | None,
) -> None:
    data.qpos[qpos_addr["joint_x"]] = row["robot_x"]
    data.qpos[qpos_addr["joint_y"]] = row["robot_y"]
    data.qpos[qpos_addr["joint_yaw"]] = row["robot_yaw_rad"]
    data.qvel[qvel_addr["joint_x"]] = row.get("robot_vx", 0.0)
    data.qvel[qvel_addr["joint_y"]] = row.get("robot_vy", 0.0)
    data.qvel[qvel_addr["joint_yaw"]] = yaw_rate

    for wheel in WHEEL_ORDER:
        data.qpos[qpos_addr[STEER_JOINT[wheel]]] = math.radians(row[f"{wheel}_steer_deg"])
        speed = row[f"{wheel}_wheel_speed"]
        drive_angles[wheel] += speed / max(wheel_radius, 1e-6) * dt
        data.qpos[qpos_addr[DRIVE_JOINT[wheel]]] = drive_angles[wheel]
        data.qvel[qvel_addr[DRIVE_JOINT[wheel]]] = speed / max(wheel_radius, 1e-6)

    if target_mocap is not None:
        data.mocap_pos[target_mocap] = (row["target_x"], row["target_y"], 0.38)
        data.mocap_quat[target_mocap] = (1.0, 0.0, 0.0, 0.0)
    if ref_mocap is not None:
        data.mocap_pos[ref_mocap] = (row["ref_x"], row["ref_y"], 0.38)
        data.mocap_quat[ref_mocap] = (1.0, 0.0, 0.0, 0.0)

    mujoco.mj_forward(model, data)


def render(args: argparse.Namespace) -> None:
    eval_dir = Path(args.eval_dir)
    csv_path = Path(args.csv) if args.csv else eval_dir / "episode_000_timeseries.csv"
    output = Path(args.output) if args.output else eval_dir / "episode_000_mujoco_tracking.mp4"
    preview = None if args.no_preview else (
        Path(args.preview) if args.preview else eval_dir / "episode_000_mujoco_tracking_preview.png"
    )

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = json.load(f)
    xml_path = Path(args.xml_path or config["xml_path"])
    rows = _read_rows(csv_path)
    if not rows:
        raise RuntimeError(f"No rows in {csv_path}")

    times = np.array([row["time_s"] for row in rows], dtype=float)
    dt_all = np.diff(times, prepend=times[0])
    if len(dt_all) > 1:
        dt_all[0] = dt_all[1]
    yaws = np.unwrap(np.array([row["robot_yaw_rad"] for row in rows], dtype=float))
    yaw_rates = np.gradient(yaws, times) if len(rows) > 1 else np.zeros_like(yaws)

    wheel_radius = args.wheel_radius
    if wheel_radius is None:
        wheel_radius = float(config.get("wheel_radius", 0.12))

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(args.width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(args.height))
    data = mujoco.MjData(model)
    qpos_addr = {name: _joint_qpos_addr(model, name) for name in ("joint_x", "joint_y", "joint_yaw")}
    qvel_addr = {name: _joint_dof_addr(model, name) for name in ("joint_x", "joint_y", "joint_yaw")}
    for wheel in WHEEL_ORDER:
        qpos_addr[STEER_JOINT[wheel]] = _joint_qpos_addr(model, STEER_JOINT[wheel])
        qpos_addr[DRIVE_JOINT[wheel]] = _joint_qpos_addr(model, DRIVE_JOINT[wheel])
        qvel_addr[DRIVE_JOINT[wheel]] = _joint_dof_addr(model, DRIVE_JOINT[wheel])

    target_mocap = _mocap_id(model, "target_ball")
    ref_mocap = _mocap_id(model, "follow_ref")

    robot_x = np.array([row["robot_x"] for row in rows])
    robot_y = np.array([row["robot_y"] for row in rows])
    ref_x = np.array([row["ref_x"] for row in rows])
    ref_y = np.array([row["ref_y"] for row in rows])
    cx = 0.5 * float(max(np.max(robot_x), np.max(ref_x)) + min(np.min(robot_x), np.min(ref_x)))
    cy = 0.5 * float(max(np.max(robot_y), np.max(ref_y)) + min(np.min(robot_y), np.min(ref_y)))
    span_x = float(max(np.max(robot_x) - np.min(robot_x), np.max(ref_x) - np.min(ref_x), 1.0))
    span_y = float(max(np.max(robot_y) - np.min(robot_y), np.max(ref_y) - np.min(ref_y), 1.0))

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (cx, cy, 0.15)
    camera.distance = max(7.0, args.distance_scale * max(span_x, span_y))
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    drive_angles = {wheel: 0.0 for wheel in WHEEL_ORDER}
    frame_indices = list(range(0, len(rows), max(args.stride, 1)))
    if frame_indices[-1] != len(rows) - 1:
        frame_indices.append(len(rows) - 1)

    actual_xy = np.column_stack([robot_x, robot_y])
    ref_xy = np.column_stack([ref_x, ref_y])

    output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output, fps=args.fps, codec="libx264", quality=args.quality, macro_block_size=16) as writer:
        for out_i, src_i in enumerate(frame_indices):
            _set_state(
                model,
                data,
                rows[src_i],
                qpos_addr,
                qvel_addr,
                drive_angles,
                max(float(dt_all[src_i]), 0.0),
                float(yaw_rates[src_i]),
                wheel_radius,
                target_mocap,
                ref_mocap,
            )
            renderer.update_scene(data, camera=camera)
            frame = renderer.render()
            if args.inset:
                _draw_inset(frame, actual_xy, ref_xy, src_i)
            writer.append_data(frame)
            if preview and out_i == len(frame_indices) // 2:
                imageio.imwrite(preview, frame)

    print(f"WROTE {output}")
    print(f"FRAMES {len(frame_indices)} FPS {args.fps} SIZE {args.width}x{args.height}")
    if preview:
        print(f"PREVIEW {preview}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--csv")
    parser.add_argument("--xml-path")
    parser.add_argument("--output")
    parser.add_argument("--preview")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--quality", type=int, default=8)
    parser.add_argument("--wheel-radius", type=float)
    parser.add_argument("--azimuth", type=float, default=90.0)
    parser.add_argument("--elevation", type=float, default=-88.0)
    parser.add_argument("--distance-scale", type=float, default=1.6)
    parser.add_argument("--inset", action="store_true")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
