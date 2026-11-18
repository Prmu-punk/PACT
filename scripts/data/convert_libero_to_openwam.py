#!/usr/bin/env python3
"""Convert a downloaded LIBERO dataset to OpenWAM native EEF10.

The input files are read without modification. Video files are hard-linked by
default so the converted dataset does not duplicate encoded video; parquet and
metadata files are newly written.

Example:

    python scripts/data/convert_libero_to_openwam.py \
        --source-root data/libero_mujoco3.3.2 \
        --output-root data/libero_mujoco3.3.2_openwam

The bridge noise endpoints are intentionally not materialized here.  The
training step samples them from the clean action and VAE latent online.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from openwam.dataloader.libero import (
        EEF10_DIM,
        EEF10_NAMES,
        GRIPPER_CONVENTION,
        NATIVE_ACTION_NAMES,
        OUTPUT_REPRESENTATION,
    )
    from openwam.dataloader.utils.libero_conversion import (
        axis_angle_to_rot6d,
        qpos_to_open_scale,
        convert_action7_to_eef10,
        convert_state_to_eef10,
        stratified_episode_splits,
    )
except ModuleNotFoundError as exc:
    # Dataset conversion should also be runnable in a lightweight preprocessing
    # environment that has numpy/scipy/pyarrow but does not have torch yet.
    if exc.name != "torch":
        raise
    import importlib.util

    _helper_path = _REPO_ROOT / "openwam/dataloader/utils/libero_conversion.py"
    _spec = importlib.util.spec_from_file_location("_openwam_libero_conversion", _helper_path)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"cannot load {_helper_path}") from exc
    _helper = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_helper)
    convert_action7_to_eef10 = _helper.convert_action7_to_eef10
    axis_angle_to_rot6d = _helper.axis_angle_to_rot6d
    qpos_to_open_scale = _helper.qpos_to_open_scale
    convert_state_to_eef10 = _helper.convert_state_to_eef10
    stratified_episode_splits = _helper.stratified_episode_splits
    EEF10_DIM = 10
    EEF10_NAMES = [
        "eef_x", "eef_y", "eef_z", "rot6d_col0_x", "rot6d_col0_y", "rot6d_col0_z",
        "rot6d_col1_x", "rot6d_col1_y", "rot6d_col1_z", "gripper_open_scale",
    ]
    NATIVE_ACTION_NAMES = [
        "eef_native_delta_x", "eef_native_delta_y", "eef_native_delta_z",
        "eef_native_delta_rot6d_col0_x", "eef_native_delta_rot6d_col0_y",
        "eef_native_delta_rot6d_col0_z", "eef_native_delta_rot6d_col1_x",
        "eef_native_delta_rot6d_col1_y", "eef_native_delta_rot6d_col1_z", "gripper_open_command",
    ]
    GRIPPER_CONVENTION = "minus1_closed_plus1_open"
    OUTPUT_REPRESENTATION = "native_delta_eef10"

SOURCE_ACTION_COLUMN = "action"
SOURCE_STATE_COLUMN = "observation.state"
SOURCE_EE_COLUMN = "observation.states.ee_state"
SOURCE_GRIPPER_COLUMN = "observation.states.gripper_state"


def _jsonable_stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
    }


def _replace_list_column(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise KeyError(f"parquet table is missing {name!r}")
    column = pa.array(values.tolist(), type=pa.list_(pa.float32()))
    return table.set_column(index, name, column)


def _convert_parquet(source: Path, destination: Path, source_format: str = "lerobot") -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(source)
    native = source_format == "libero-plus"
    required = {SOURCE_ACTION_COLUMN, SOURCE_STATE_COLUMN} if native else {
        SOURCE_ACTION_COLUMN, SOURCE_EE_COLUMN, SOURCE_GRIPPER_COLUMN}
    missing = sorted(required.difference(table.column_names))
    if missing:
        raise KeyError(f"{source} is missing required columns: {missing}")

    actions = np.stack(table[SOURCE_ACTION_COLUMN].to_pylist()).astype(np.float32)
    if native:
        state = np.stack(table[SOURCE_STATE_COLUMN].to_pylist()).astype(np.float32)
        ee_state, gripper_state = state[:, :6], state[:, 6:]
    else:
        ee_state = np.stack(table[SOURCE_EE_COLUMN].to_pylist()).astype(np.float32)
        gripper_state = np.stack(table[SOURCE_GRIPPER_COLUMN].to_pylist()).astype(np.float32)
    if actions.shape[-1] != 7:
        raise ValueError(f"{source} action must be 7-D, got {actions.shape}")
    if ee_state.shape[-1] != 6 or gripper_state.shape[-1] != 2:
        raise ValueError(
            f"{source} state columns must be 6-D/2-D, got {ee_state.shape}/{gripper_state.shape}"
        )
    if not np.isfinite(actions).all() or not np.isfinite(ee_state).all() or not np.isfinite(gripper_state).all():
        raise ValueError(f"{source} contains NaN or infinity")
    lower = -1.0 if native else 0.0
    if actions[:, 6].min() < lower or actions[:, 6].max() > 1.0:
        raise ValueError(
            f"{source} action gripper is outside the expected source [{lower}, 1] range: "
            f"min={actions[:, 6].min()} max={actions[:, 6].max()}"
        )

    if native:
        converted_action = np.concatenate((actions[:, :3], axis_angle_to_rot6d(actions[:, 3:6]), -actions[:, 6:7]), axis=-1)
        converted_state = np.concatenate((ee_state[:, :3], axis_angle_to_rot6d(ee_state[:, 3:6]), qpos_to_open_scale(gripper_state)), axis=-1)
    else:
        converted_action = convert_action7_to_eef10(actions)
        converted_state = convert_state_to_eef10(ee_state, gripper_state)
    table = _replace_list_column(table, SOURCE_ACTION_COLUMN, converted_action)
    if SOURCE_STATE_COLUMN in table.column_names:
        table = _replace_list_column(table, SOURCE_STATE_COLUMN, converted_state)
    else:
        state_column = pa.array(converted_state.tolist(), type=pa.list_(pa.float32()))
        table = table.append_column(SOURCE_STATE_COLUMN, state_column)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".parquet.tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return converted_action, converted_state


def _copy_or_link(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        # ``source`` is often a repo-relative path when the CLI is invoked
        # from the workspace.  Store an absolute target so links remain valid
        # regardless of the eventual working directory.
        destination.symlink_to(source.resolve())
    elif mode == "hardlink":
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
    else:
        shutil.copy2(source, destination)


def _copy_dataset_files(source: Path, destination: Path, link_mode: str, source_format: str) -> None:
    """Copy non-parquet files while avoiding source mutation and video duplication."""

    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if path.is_dir() or relative.parts[0] in {"data", ".cache"}:
            continue
        if relative.as_posix() in {"meta/info.json", "meta/episodes_stats.jsonl"}:
            continue
        _copy_or_link(path, destination / relative, link_mode)

    for path in source.rglob("*.parquet"):
        relative = path.relative_to(source)
        if relative.parts[0] != "data":
            continue
        _convert_parquet(path, destination / relative, source_format)


def _update_info(source: Path, destination: Path, source_format: str) -> None:
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    features = info.setdefault("features", {})
    features[SOURCE_ACTION_COLUMN]["shape"] = [EEF10_DIM]
    features[SOURCE_ACTION_COLUMN]["names"] = NATIVE_ACTION_NAMES
    features[SOURCE_STATE_COLUMN]["shape"] = [EEF10_DIM]
    features[SOURCE_STATE_COLUMN]["names"] = EEF10_NAMES
    # The downloaded LIBERO export is LeRobot v2.1 (one parquet/video file per
    # episode).  The reader consumes the equivalent v3 manifest contract, so
    # use canonical chunk/file placeholders after conversion.
    info["data_path"] = "data/chunk-{chunk_index:03d}/episode_{file_index:06d}.parquet"
    info["video_path"] = "videos/chunk-{chunk_index:03d}/{video_key}/episode_{file_index:06d}.mp4"
    info["conversion"] = {
        "output_representation": OUTPUT_REPRESENTATION,
        "action_dim": EEF10_DIM,
        "state_dim": EEF10_DIM,
        "action_names": NATIVE_ACTION_NAMES,
        "state_names": EEF10_NAMES,
        "source_action": "[delta_xyz, delta_axis_angle_xyz, gripper_open_01]",
        "source_state": "[xyz, euler_xyz, gripper_qpos_left_right]",
        "rotation_action": "axis_angle_exp_map_to_rot6d_first_two_columns",
        "rotation_state": "euler_xyz_to_rot6d_first_two_columns",
        "gripper_convention": GRIPPER_CONVENTION,
        "gripper_action_conversion": "2 * source_open_01 - 1",
        "gripper_state_conversion": "2 * (qpos_left-qpos_right) / 0.08 - 1, clipped",
    }
    if source_format == "libero-plus":
        info["conversion"].update(
            source_action="[delta_xyz, delta_axis_angle_xyz, gripper_close_command]",
            source_state="[xyz, axis_angle_xyz, gripper_qpos_left_right]",
            rotation_state="axis_angle_exp_map_to_rot6d_first_two_columns",
            gripper_action_conversion="-source_close_command",
        )
    (destination / "meta/info.json").write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")


def _write_episode_manifest(destination: Path) -> None:
    """Create the v3 episode table for converted per-episode files."""

    rows: list[dict[str, int]] = []
    data_files = sorted((destination / "data").glob("chunk-*/episode_*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"no converted episode parquet files under {destination / 'data'}")
    cameras = sorted({
        path.parent.name
        for path in (destination / "videos").glob("chunk-*/*/episode_*.mp4")
    })
    episodes = {row["episode_index"]: row for row in (
        json.loads(line) for line in (destination / "meta/episodes.jsonl").read_text().splitlines() if line.strip())}
    if not cameras:
        raise FileNotFoundError(f"no converted episode videos under {destination / 'videos'}")

    for data_path in data_files:
        chunk_index = int(data_path.parent.name.removeprefix("chunk-"))
        episode_index = int(data_path.stem.removeprefix("episode_"))
        table = pq.read_table(data_path, columns=["episode_index"])
        physical_ids = np.asarray(table["episode_index"].to_numpy(zero_copy_only=False), dtype=np.int64)
        if physical_ids.size == 0 or not np.all(physical_ids == episode_index):
            raise ValueError(f"{data_path} has inconsistent episode_index values")
        row = {
            "episode_index": episode_index,
            "length": int(table.num_rows),
            "dataset_from_index": 0,
            "data/chunk_index": chunk_index,
            "data/file_index": episode_index,
            "tasks": episodes[episode_index]["tasks"],
        }
        for camera in cameras:
            row[f"videos/{camera}/chunk_index"] = chunk_index
            row[f"videos/{camera}/file_index"] = episode_index
        rows.append(row)

    rows.sort(key=lambda row: row["episode_index"])
    manifest_dir = destination / "meta/episodes"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), manifest_dir / "episodes.parquet", compression="zstd")


def _write_tasks_manifest(destination: Path) -> None:
    """Convert the v2.1 JSONL prompt table to the reader's parquet contract."""

    source = destination / "meta/tasks.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"missing prompt table: {source}")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any("task_index" not in row or "task" not in row for row in rows):
        raise ValueError(f"invalid prompt table: {source}")
    task_indices = [int(row["task_index"]) for row in rows]
    tasks = [str(row["task"]).strip() for row in rows]
    if len(set(task_indices)) != len(task_indices) or any(not text for text in tasks):
        raise ValueError(f"prompt table has duplicate indices or blank tasks: {source}")
    # pandas uses the index as the prompt text; preserving that convention
    # keeps the existing reader path shared with all other datasets.
    import pandas as pd

    pd.DataFrame({"task_index": task_indices}, index=tasks).to_parquet(
        destination / "meta/tasks.parquet", index=True, engine="pyarrow"
    )


def _write_episode_splits(destination: Path, *, seed: int = 42) -> None:
    episodes_path = destination / "meta/episodes.jsonl"
    records = [
        json.loads(line)
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    splits = stratified_episode_splits(records, seed=seed)
    info_path = destination / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["splits"] = splits
    info_path.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")


def _update_episode_stats(source: Path, destination: Path) -> None:
    source_path = source / "meta/episodes_stats.jsonl"
    if not source_path.is_file():
        return
    output_lines = []
    converted_by_episode: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for parquet_path in sorted((destination / "data").rglob("*.parquet")):
        table = pq.read_table(parquet_path, columns=["episode_index", "action", "observation.state"])
        episode = np.asarray(table["episode_index"].to_numpy(zero_copy_only=False)).reshape(-1)
        actions = np.stack(table["action"].to_pylist()).astype(np.float32)
        states = np.stack(table[SOURCE_STATE_COLUMN].to_pylist()).astype(np.float32)
        for episode_id in np.unique(episode):
            mask = episode == episode_id
            bucket = converted_by_episode.setdefault(int(episode_id), ([], []))
            bucket[0].append(actions[mask])
            bucket[1].append(states[mask])

    for line in source_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        episode_id = int(record["episode_index"])
        action_parts, state_parts = converted_by_episode.get(episode_id, ([], []))
        if action_parts:
            record.setdefault("stats", {})[SOURCE_ACTION_COLUMN] = _jsonable_stats(np.concatenate(action_parts))
            record.setdefault("stats", {})[SOURCE_STATE_COLUMN] = _jsonable_stats(np.concatenate(state_parts))
        output_lines.append(json.dumps(record, separators=(",", ":")))
    (destination / "meta/episodes_stats.jsonl").write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def _feature_stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    quantiles = np.quantile(values, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
        "q01": quantiles[0].tolist(),
        "q10": quantiles[1].tolist(),
        "q50": quantiles[2].tolist(),
        "q90": quantiles[3].tolist(),
        "q99": quantiles[4].tolist(),
    }


def _write_normalization_stats(destination: Path) -> None:
    info = json.loads((destination / "meta/info.json").read_text(encoding="utf-8"))
    train_episodes = set(info.get("splits", {}).get("train", []))
    if not train_episodes:
        raise ValueError(f"{destination}: train split is empty or missing")
    actions: list[np.ndarray] = []
    states: list[np.ndarray] = []
    for path in sorted((destination / "data").rglob("*.parquet")):
        episode_index = int(path.stem.removeprefix("episode_"))
        if episode_index not in train_episodes:
            continue
        table = pq.read_table(path, columns=[SOURCE_ACTION_COLUMN, SOURCE_STATE_COLUMN])
        actions.append(np.stack(table[SOURCE_ACTION_COLUMN].to_pylist()).astype(np.float32))
        states.append(np.stack(table[SOURCE_STATE_COLUMN].to_pylist()).astype(np.float32))
    action_values = np.concatenate(actions, axis=0)
    state_values = np.concatenate(states, axis=0)
    action_stats = _feature_stats(action_values)
    state_stats = _feature_stats(state_values)
    # Rot6d is a geometric representation; OpenWAM deliberately leaves these
    # dimensions unnormalized and pins their stats to the identity contract.
    for stats in (action_stats, state_stats):
        for key, value in {"min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0, "mean": 0.0, "std": 1.0}.items():
            for dim in range(3, 9):
                stats[key][dim] = value
        stats["representation"] = OUTPUT_REPRESENTATION
        stats["gripper_convention"] = GRIPPER_CONVENTION
    action_stats.update({"num_timesteps": int(action_values.shape[0]), "pool": "action_only"})
    action_stats["action_semantics"] = "native normalized LIBERO delta command"
    state_stats.update({"num_timesteps": int(state_values.shape[0]), "pool": "state_only"})
    state_stats["state_semantics"] = "achieved EEF pose"
    output = destination / "meta/libero_normalization_stats.npy"
    np.save(output, {"eef": action_stats, "eef_state": state_stats}, allow_pickle=True)


def convert_dataset(source: Path, destination: Path, link_mode: str = "hardlink", source_format: str = "lerobot") -> None:
    if not (source / "meta/info.json").is_file():
        raise FileNotFoundError(f"{source} is not a LeRobot v3 dataset (missing meta/info.json)")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"output directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    _copy_dataset_files(source, destination, link_mode, source_format)
    _update_info(source, destination, source_format)
    _write_episode_manifest(destination)
    _write_tasks_manifest(destination)
    _write_episode_splits(destination)
    _update_episode_stats(source, destination)
    _write_normalization_stats(destination)
    conversion = {
        "source_format": source_format,
        "output_representation": OUTPUT_REPRESENTATION,
        "action_dim": EEF10_DIM,
        "state_dim": EEF10_DIM,
        "action_semantics": "native LIBERO delta xyz + exp(delta axis-angle) rot6d + absolute gripper open command",
        "state_semantics": "achieved absolute EEF xyz + absolute rotation as rot6d + gripper open scale",
        "gripper_convention": GRIPPER_CONVENTION,
        "gripper_open_width_m": 0.08,
        "video_files": f"{link_mode} from source; source remains untouched",
        "bridge_noise": "sampled online during training; not stored",
    }
    (destination / "meta/conversion.json").write_text(json.dumps(conversion, indent=2) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--link-mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    parser.add_argument("--source-format", choices=("lerobot", "libero-plus"), default="lerobot")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if (args.source_root / "meta/info.json").is_file():
        convert_dataset(args.source_root, args.output_root, args.link_mode, args.source_format)
        print(f"Converted {args.source_root} -> {args.output_root}", flush=True)
        return
    sources = sorted(
        path for path in args.source_root.iterdir() if path.is_dir() and (path / "meta/info.json").is_file()
    )
    if not sources:
        raise FileNotFoundError(f"no LeRobot v3 datasets found under {args.source_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    converted = []
    for source in sources:
        destination = args.output_root / source.name
        print(f"Converting {source} -> {destination}")
        convert_dataset(source, destination, link_mode=args.link_mode, source_format=args.source_format)
        converted.append(destination.name)
    (args.output_root / "manifest.json").write_text(
        json.dumps(
            {
                "format": "openwam_libero_native_delta_eef10",
                "buckets": converted,
                "action_dim": EEF10_DIM,
                "bridge_noise": "online",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Converted {len(sources)} datasets under {args.output_root}")


if __name__ == "__main__":
    main()
