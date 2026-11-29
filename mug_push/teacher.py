"""What the teacher's ONNX expects and returns, as pure functions the cell runner calls.

Matches mug_push/task: observations relative to default_joint_pos (radians), joint velocity (finite
difference here; training reads the sim's), mug position in the robot base frame, mug yaw as (cos, sin) of
its x axis, the target square's center, the last raw action; action = clip(a * scale, ±scale) added to the
measured joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cell import JAW_CLOSED, JAW_OPEN, SO101_JOINT_LIMITS_DEGS


@dataclass(frozen=True)
class Contract:
    joint_names: list[str]
    default: np.ndarray
    action_scale: float
    dt: float
    terms: list[tuple[str, int]]


def load_contract(onnx_path: str) -> Contract:
    """mjlab writes lists comma-joined, numbers as {:.3f} (attach_metadata_to_onnx / list_to_csv_str)."""
    import onnx

    meta = {p.key: p.value for p in onnx.load(onnx_path, load_external_data=False).metadata_props}
    csv = lambda k: meta[k].split(",")  # noqa: E731
    return Contract(joint_names=csv("joint_names"),
                    default=np.array([float(x) for x in csv("default_joint_pos")]),  # rounded to 1 mrad
                    action_scale=float(meta["action_scale"]), dt=float(meta["policy_dt"]),
                    terms=list(zip(csv("observation_names"), [int(float(d)) for d in csv("observation_dims")])))


def jaw_to_pct(q: float) -> float:
    return 100.0 * (q - JAW_CLOSED) / (JAW_OPEN - JAW_CLOSED)


def pct_to_jaw(pct: float) -> float:
    return JAW_CLOSED + pct / 100.0 * (JAW_OPEN - JAW_CLOSED)


def observation(c: Contract, q, q_prev, mug_xyz, mug_quat_wxyz, target_xy, last_action) -> np.ndarray:
    w, x, y, z = mug_quat_wxyz
    xaxis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)])  # first column of R, x and y rows
    parts = {
        "joint_pos": np.asarray(q) - c.default,
        "joint_vel": (np.asarray(q) - np.asarray(q_prev)) / c.dt,
        "mug_pos": np.asarray(mug_xyz, dtype=float),
        "mug_yaw": xaxis / max(np.linalg.norm(xaxis), 1e-9),
        "target_xy": np.asarray(target_xy, dtype=float),
        "last_action": np.asarray(last_action, dtype=float),
    }
    out = np.concatenate([parts[name] for name, _ in c.terms]).astype(np.float32)
    assert out.shape[0] == sum(d for _, d in c.terms), (out.shape, c.terms)
    return out


def targets(c: Contract, q, action) -> np.ndarray:
    t = np.asarray(q, dtype=float) + np.clip(np.asarray(action) * c.action_scale, -c.action_scale, c.action_scale)
    t[-1] = min(JAW_OPEN, max(JAW_CLOSED, t[-1]))  # training's ctrlrange clamps the jaw; set rejects >100 / <0
    return t


def label_degrees(t) -> list[float]:
    """The 5 arm targets (radians) as the label arm's joints: degrees, inside the limits it accepts."""
    lo, hi = np.array(SO101_JOINT_LIMITS_DEGS).T
    return np.clip(np.degrees(np.asarray(t, dtype=float)[:5]), lo, hi).tolist()


def mug_on_target(mug_xy, target_xy, size: float) -> bool:
    return bool(np.all(np.abs(np.asarray(mug_xy)[:2] - np.asarray(target_xy)) <= size / 2))


def tilt_cos(quat_wxyz) -> float:
    """cos of the mug z axis' tilt from vertical (R[2, 2]); training calls < cos 30° tipped."""
    _, x, y, _ = quat_wxyz
    return 1 - 2 * (x * x + y * y)
