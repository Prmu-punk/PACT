#!/usr/bin/env python3
"""Generate test-set bridge videos with LIBERO action rollouts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf

from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d
from openwam.dataloader.registry import build_dataset
from openwam.deploy.model_loader import load_from_checkpoint_dir


DATASET_BUCKETS = {
    "libero_10_no_noops_lerobot": "libero_10",
    "libero_goal_no_noops_lerobot": "libero_goal",
    "libero_object_no_noops_lerobot": "libero_object",
    "libero_spatial_no_noops_lerobot": "libero_spatial",
}


def read_episode_tasks(dataset_dir: Path) -> dict[int, str]:
    episodes = dataset_dir / "meta" / "episodes.jsonl"
    return {
        int(item["episode_index"]): str(item["tasks"][0])
        for item in (json.loads(line) for line in episodes.open(encoding="utf-8"))
    }


def locate_sample(dataset, index: int) -> dict:
    bucket_index = int(np.searchsorted(dataset._cum_lens, index, side="right") - 1)
    local_index = index - int(dataset._cum_lens[bucket_index])
    bucket = dataset.buckets[bucket_index]
    episode_local = int(np.searchsorted(bucket._cum_n_starts, local_index, side="right") - 1)
    episode_row = bucket._eps_df.iloc[episode_local]
    episode_index = int(episode_row["episode_index"])
    episode_tasks = read_episode_tasks(bucket._dataset_dir)
    task_text = episode_tasks[episode_index]
    return {
        "index": int(index),
        "bucket": bucket,
        "bucket_name": bucket._dataset_dir.name,
        "suite_name": DATASET_BUCKETS[bucket._dataset_dir.name],
        "episode_index": episode_index,
        "task_text": task_text,
        "episode_local": episode_local,
        "offset": int(
            bucket._ep_valid_start[episode_local]
            + (local_index - int(bucket._cum_n_starts[episode_local])) * bucket._window_stride
        ),
    }


def select_samples(dataset, count: int = 5) -> list[dict]:
    candidates = []
    for bucket_index, bucket in enumerate(dataset.buckets):
        base = int(dataset._cum_lens[bucket_index])
        for episode_local in range(len(bucket._eps_df)):
            valid_start = int(bucket._ep_valid_start[episode_local])
            valid_end = int(bucket._ep_valid_end[episode_local])
            window_count = int(bucket._cum_n_starts[episode_local + 1] - bucket._cum_n_starts[episode_local])
            for window_local in range(window_count):
                offset = valid_start + window_local * bucket._window_stride
                if min(bucket._num_frames, valid_end - offset) == bucket._num_frames:
                    candidates.append(base + int(bucket._cum_n_starts[episode_local]) + window_local)
    indices = np.linspace(0, len(candidates) - 1, count, dtype=np.int64).tolist()
    return [locate_sample(dataset, candidates[index]) for index in indices]


def resolve_standard_task(suite_name: str, language: str) -> tuple[Path, Path, str]:
    from libero.libero import get_libero_path

    task_key = language.strip().lower().replace(" ", "_")
    suite_dir = Path(get_libero_path("bddl_files")) / suite_name
    task_names = [
        Path(line.strip()).stem
        for line in (suite_dir / "tasks_info.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matches = [
        name
        for name in task_names
        if name == task_key or name.endswith(f"_{task_key}")
    ]
    if len(matches) != 1:
        raise LookupError(f"Expected one standard LIBERO task for {language!r}, got {matches}")
    task_name = matches[0]
    bddl_file = suite_dir / f"{task_name}.bddl"
    init_file = Path(get_libero_path("init_states")) / suite_name / f"{task_name}.pruned_init"
    return bddl_file, init_file, task_name


def rollout(
    bddl_file: Path,
    init_file: Path,
    target_initial_state: np.ndarray,
    prefix_actions: np.ndarray,
    actions: np.ndarray,
) -> tuple[list[np.ndarray], int]:
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_heights=384,
        camera_widths=320,
    )
    try:
        env.seed(42)
        env.reset()
        init_states = torch.load(init_file, weights_only=False)
        init_positions = []
        for init_state in init_states:
            obs = env.set_init_state(init_state)
            init_positions.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32))
        init_index = int(
            np.argmin(
                np.linalg.norm(
                    np.stack(init_positions) - np.asarray(target_initial_state[:3], dtype=np.float32),
                    axis=1,
                )
            )
        )
        obs = env.set_init_state(init_states[init_index])
        for action in prefix_actions:
            obs, _, _, _ = env.step(action)
        frames = [np.asarray(obs["agentview_image"], dtype=np.uint8)]
        for step, action in enumerate(actions):
            obs, _, _, _ = env.step(action)
            if (step + 1) % 4 == 0:
                frames.append(np.asarray(obs["agentview_image"], dtype=np.uint8))
        return frames[:9], init_index
    finally:
        env.close()


def as_frames(value) -> list[np.ndarray]:
    return [np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in value]


def orient_rollout_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    return [frame[::-1, ::-1].copy() for frame in frames]


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    writer = imageio.get_writer(str(path), fps=8, codec="libx264", quality=8)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def make_composite(top: list[np.ndarray], bottom: list[np.ndarray]) -> list[np.ndarray]:
    if len(top) != len(bottom):
        raise ValueError(f"rollout and prediction frame counts differ: {len(top)} vs {len(bottom)}")
    return [np.concatenate((upper, lower), axis=0) for upper, lower in zip(top, bottom)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-name", default="checkpoint_step_6000.safetensors")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--direction", type=int, choices=(0, 1), required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    dataset = build_dataset(cfg.dataloader, split="test")
    samples = select_samples(dataset, count=args.count)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    _, architecture = load_from_checkpoint_dir(
        str(args.checkpoint_dir), device=device, ckpt_name=args.checkpoint_name
    )
    architecture.to(device).eval()

    os.environ.setdefault("PYTHONHASHSEED", "0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for slot, record in enumerate(samples):
        sample = dataset[record["index"]]
        inputs = architecture.prepare_inputs([sample])
        with torch.no_grad():
            result = architecture.sample_bidirectional_bridge(
                inputs,
                direction=args.direction,
                num_inference_steps=args.steps,
                seed=42 + slot,
            )
            predicted_video = architecture.video_backbone.decode_video(
                result["video_latents"], tiled=False
            )
        predicted_frames = as_frames(predicted_video)
        raw_action = record["bucket"].unnormalize_action(
            sample["action"].numpy()
        )
        if args.direction == 1:
            predicted_action = result["actions"][0].float().cpu().numpy()
            predicted_action = record["bucket"].unnormalize_action(predicted_action)
            rollout_action = predicted_action
        else:
            rollout_action = raw_action

        bddl_file, init_file, task_name = resolve_standard_task(
            record["suite_name"], record["task_text"]
        )
        prefix_table = record["bucket"]._load_data_table(
            int(record["bucket"]._eps_df.iloc[record["episode_local"]]["data/chunk_index"]),
            int(record["bucket"]._eps_df.iloc[record["episode_local"]]["data/file_index"]),
        )
        prefix_start = int(record["bucket"]._ep_data_row_offset[record["episode_local"]])
        if record["offset"] == 0:
            prefix_actions = np.empty((0, 7), dtype=np.float32)
        else:
            prefix_actions = record["bucket"]._raw_action_eef10(
                prefix_table.slice(prefix_start, record["offset"]).to_pandas()
            )
            prefix_actions = np.asarray(
                [native_eef10_to_libero7d(action) for action in prefix_actions],
                dtype=np.float32,
            ).reshape(-1, 7)
        runtime_actions = np.stack([native_eef10_to_libero7d(action) for action in rollout_action])
        target_initial_state = np.asarray(
            prefix_table["observation.state"][0].as_py(), dtype=np.float32
        )
        rollout_frames, init_index = rollout(
            bddl_file,
            init_file,
            target_initial_state,
            prefix_actions,
            runtime_actions,
        )
        rollout_frames = orient_rollout_frames(rollout_frames)
        gt_frames = as_frames(sample["video"])
        if args.direction == 0:
            top, bottom = rollout_frames, predicted_frames
            stem = f"forward_{slot:02d}"
        else:
            top, bottom = gt_frames, rollout_frames
            stem = f"reverse_{slot:02d}"
        composite = make_composite(top, bottom)
        write_video(args.output_dir / f"{stem}.mp4", composite)
        np.save(args.output_dir / f"{stem}_actions.npy", rollout_action)
        summary.append(
            {
                **{
                    key: record[key]
                    for key in ("index", "bucket_name", "episode_index", "task_text", "offset")
                },
                "init_index": init_index,
                "suite": record["suite_name"],
                "task_name": task_name,
                "direction": args.direction,
            }
        )
        print(f"[{slot + 1}/{len(samples)}] {args.output_dir / f'{stem}.mp4'}", flush=True)
    (args.output_dir / "samples.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
