"""Conversion helpers for the canonical OpenWAM LIBERO action contract.

This module converts LeRobot v3 LIBERO fields to OpenWAM's native
representation:

    action = [delta_xyz(3), rot6d(exp(delta_axis_angle(3))), open_scale(1)]
    state  = [absolute_xyz(3), rot6d(absolute_euler_xyz(3)), open_scale(1)]

The source action's first six values are LIBERO Cartesian/axis-angle delta
commands and its last value is an absolute 0/1 gripper-open command.  Source
state rotations are absolute Euler XYZ values and source gripper state is the
two-finger qpos pair.  These conventions are recorded by the conversion
script in ``meta/conversion.json``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Final, Iterable

import numpy as np
from scipy.spatial.transform import Rotation

# Keep this helper independent of the full dataloader import graph.  The
# conversion script can then be used in a lightweight preprocessing process
# without constructing a model or importing torch.
EEF10_DIM: Final[int] = 10
LIBERO_GRIPPER_WIDTH_OPEN: Final[float] = 0.08


def stratified_episode_splits(
    episode_records: Iterable[dict],
    *,
    seed: int = 42,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
) -> dict[str, list[int]]:
    """Split episode ids within each task, keeping trajectories disjoint."""

    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ValueError("val_fraction and test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be less than 1")

    by_task: dict[str, list[int]] = defaultdict(list)
    seen: set[int] = set()
    for record in episode_records:
        episode_index = int(record["episode_index"])
        tasks = record.get("tasks")
        if not isinstance(tasks, list) or len(tasks) != 1 or not str(tasks[0]).strip():
            raise ValueError(f"episode {episode_index} must declare exactly one non-empty task")
        if episode_index in seen:
            raise ValueError(f"duplicate episode_index {episode_index}")
        seen.add(episode_index)
        by_task[str(tasks[0])].append(episode_index)

    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for task in sorted(by_task):
        episode_ids = np.asarray(sorted(by_task[task]), dtype=np.int64)
        rng.shuffle(episode_ids)
        count = len(episode_ids)
        n_val = max(1, int(round(count * val_fraction))) if val_fraction else 0
        n_test = max(1, int(round(count * test_fraction))) if test_fraction else 0
        if n_val + n_test >= count:
            raise ValueError(f"task {task!r} has only {count} episodes, too few for the requested split")
        splits["val"].extend(episode_ids[:n_val].tolist())
        splits["test"].extend(episode_ids[n_val : n_val + n_test].tolist())
        splits["train"].extend(episode_ids[n_val + n_test :].tolist())

    return {name: sorted(values) for name, values in splits.items()}


def _require_last_dim(value: np.ndarray, dim: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0 or array.shape[-1] != dim:
        raise ValueError(f"{name} must have last dimension {dim}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return array


def axis_angle_to_rot6d(axis_angle: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` exponential coordinates to first-two-column rot6d."""

    value = _require_last_dim(axis_angle, 3, "axis_angle")
    matrix = Rotation.from_rotvec(value.reshape(-1, 3)).as_matrix().reshape(value.shape[:-1] + (3, 3))
    # OpenWAM rot6d is the first two *columns*, flattened in column-major order.
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1).astype(np.float32)


def euler_xyz_to_rot6d(euler_xyz: np.ndarray) -> np.ndarray:
    """Convert absolute Euler XYZ values to OpenWAM rot6d."""

    value = _require_last_dim(euler_xyz, 3, "euler_xyz")
    matrix = Rotation.from_euler("xyz", value.reshape(-1, 3)).as_matrix().reshape(value.shape[:-1] + (3, 3))
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1).astype(np.float32)


def qpos_to_open_scale(gripper_qpos: np.ndarray) -> np.ndarray:
    """Convert LIBERO two-finger qpos to ``[-1, 1]`` open scale.

    LIBERO stores the two finger positions with opposite signs.  Their
    difference is the physical opening width, zero when closed and 0.08m when
    fully open.  OpenWAM uses -1 for closed and +1 for open.
    """

    qpos = _require_last_dim(gripper_qpos, 2, "gripper_qpos")
    width = qpos[..., 0] - qpos[..., 1]
    return np.clip(2.0 * width / LIBERO_GRIPPER_WIDTH_OPEN - 1.0, -1.0, 1.0)[..., None].astype(np.float32)


def source_open01_to_open_scale(gripper: np.ndarray) -> np.ndarray:
    """Convert source absolute 0=closed/1=open command to OpenWAM scale."""

    value = _require_last_dim(gripper, 1, "gripper")
    return (2.0 * np.clip(value, 0.0, 1.0) - 1.0).astype(np.float32)


def convert_action7_to_eef10(action: np.ndarray) -> np.ndarray:
    """Convert source LIBERO 7-D delta action to canonical OpenWAM EEF10."""

    value = _require_last_dim(action, 7, "action")
    delta_xyz = value[..., 0:3]
    delta_rot6d = axis_angle_to_rot6d(value[..., 3:6])
    gripper = source_open01_to_open_scale(value[..., 6:7])
    output = np.concatenate((delta_xyz, delta_rot6d, gripper), axis=-1)
    if output.shape[-1] != EEF10_DIM:
        raise AssertionError(f"converted action must have width {EEF10_DIM}, got {output.shape}")
    return output.astype(np.float32)


def convert_state_to_eef10(ee_state: np.ndarray, gripper_qpos: np.ndarray) -> np.ndarray:
    """Convert absolute LIBERO EEF Euler state and finger qpos to EEF10."""

    pose = _require_last_dim(ee_state, 6, "ee_state")
    qpos = _require_last_dim(gripper_qpos, 2, "gripper_qpos")
    if pose.shape[:-1] != qpos.shape[:-1]:
        raise ValueError(f"ee_state and gripper_qpos leading shapes differ: {pose.shape} vs {qpos.shape}")
    xyz = pose[..., 0:3]
    rot6d = euler_xyz_to_rot6d(pose[..., 3:6])
    gripper = qpos_to_open_scale(qpos)
    output = np.concatenate((xyz, rot6d, gripper), axis=-1)
    if output.shape[-1] != EEF10_DIM:
        raise AssertionError(f"converted state must have width {EEF10_DIM}, got {output.shape}")
    return output.astype(np.float32)


def rotation_matrix_from_rot6d(rot6d: np.ndarray) -> np.ndarray:
    """Reconstruct a rotation matrix for conversion validation."""

    value = _require_last_dim(rot6d, 6, "rot6d").astype(np.float64)
    first = value[..., 0:3]
    second = value[..., 3:6]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True).clip(min=1e-12)
    second = second - first * np.sum(first * second, axis=-1, keepdims=True)
    second = second / np.linalg.norm(second, axis=-1, keepdims=True).clip(min=1e-12)
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1)


__all__ = [
    "LIBERO_GRIPPER_WIDTH_OPEN",
    "axis_angle_to_rot6d",
    "convert_action7_to_eef10",
    "convert_state_to_eef10",
    "euler_xyz_to_rot6d",
    "qpos_to_open_scale",
    "rotation_matrix_from_rot6d",
    "source_open01_to_open_scale",
    "stratified_episode_splits",
]
