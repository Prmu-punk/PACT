#!/usr/bin/env python3
"""Evaluate bridge directions on random-action LIBERO trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

from benchmarks.libero.openwam2libero_interface import native_eef10_to_libero7d
from benchmarks.utils.action_conversion import libero_obs_to_eef10
from openwam.dataloader.registry import build_dataset
from openwam.deploy.model_loader import load_from_checkpoint_dir
from scripts.evaluate_test_rollouts import (
    as_frames,
    make_composite,
    orient_rollout_frames,
    resolve_standard_task,
    rollout,
    write_video,
)


def random_actions(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    actions = np.zeros((count, 10), dtype=np.float32)
    for start in range(0, count, 4):
        actions[start : start + 4, :3] = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
    actions[:, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    gripper = np.where((np.arange(count) // 8) % 2 == 0, 1.0, -1.0)
    actions[:, 9] = gripper
    return actions


def simulate_random_trajectory(
    bddl_file: Path,
    init_file: Path,
    actions: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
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
        obs = env.set_init_state(init_states[0])
        initial_state = libero_obs_to_eef10(
            obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
        )
        frames = [np.asarray(obs["agentview_image"], dtype=np.uint8)]
        for step_action, action in enumerate(actions, 1):
            obs, _, _, _ = env.step(native_eef10_to_libero7d(action))
            if step_action % 4 == 0:
                frames.append(np.asarray(obs["agentview_image"], dtype=np.uint8))
        return orient_rollout_frames(frames[:9]), initial_state
    finally:
        env.close()


def make_sample(bucket, frames: list[np.ndarray], actions: np.ndarray, initial_state: np.ndarray, prompt: str) -> dict:
    video = [Image.fromarray(frame) for frame in frames]
    action = bucket._normalize_array(actions)
    proprio = bucket._normalize_array(initial_state[None], bucket._state_normalization_stats)
    return {
        "video": video,
        "vace_video": None,
        "first_frame_image": [video[0]],
        "action": torch.from_numpy(action),
        "action_mask": torch.ones((actions.shape[0], actions.shape[1]), dtype=torch.bool),
        "video_mask": torch.ones(len(video), dtype=torch.bool),
        "proprio": torch.from_numpy(proprio),
        "proprio_mask": torch.ones((1, actions.shape[1]), dtype=torch.bool),
        "prompt": prompt,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-name", default="checkpoint_step_6000.safetensors")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    dataset = build_dataset(cfg.dataloader, split="test")
    bucket = next(bucket for bucket in dataset.buckets if bucket._dataset_dir.name == "libero_spatial_no_noops_lerobot")
    bddl_file, init_file, task_name = resolve_standard_task(
        "libero_spatial", "pick up the black bowl on the wooden cabinet and place it on the plate"
    )
    prompt = "pick up the black bowl on the wooden cabinet and place it on the plate"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    _, architecture = load_from_checkpoint_dir(
        str(args.checkpoint_dir), device=device, ckpt_name=args.checkpoint_name
    )
    architecture.to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for slot in range(args.count):
        actions = random_actions(32, args.seed + slot)
        frames, initial_state = simulate_random_trajectory(bddl_file, init_file, actions)
        sample = make_sample(bucket, frames, actions, initial_state, prompt)
        inputs = architecture.prepare_inputs([sample])
        with torch.no_grad():
            forward = architecture.sample_bidirectional_bridge(
                inputs, direction=0, num_inference_steps=args.steps, seed=args.seed + slot
            )
            reverse = architecture.sample_bidirectional_bridge(
                inputs, direction=1, num_inference_steps=args.steps, seed=args.seed + 1000 + slot
            )
            forward_video = architecture.video_backbone.decode_video(
                forward["video_latents"], tiled=False
            )

        random_frames = frames
        forward_composite = make_composite(random_frames, as_frames(forward_video))
        write_video(args.output_dir / f"random_forward_{slot:02d}.mp4", forward_composite)

        predicted_action = bucket.unnormalize_action(reverse["actions"][0].float().cpu().numpy())
        runtime_actions = np.stack([native_eef10_to_libero7d(action) for action in predicted_action])
        predicted_frames, init_index = rollout(
            bddl_file, init_file, initial_state, np.empty((0, 7), dtype=np.float32), runtime_actions
        )
        predicted_frames = orient_rollout_frames(predicted_frames)
        reverse_composite = make_composite(random_frames, predicted_frames)
        write_video(args.output_dir / f"random_reverse_{slot:02d}.mp4", reverse_composite)
        np.save(args.output_dir / f"random_actions_{slot:02d}.npy", actions)
        summary.append(
            {
                "slot": slot,
                "seed": args.seed + slot,
                "suite": "libero_spatial",
                "task_name": task_name,
                "init_index": init_index,
            }
        )
        print(f"[{slot + 1}/{args.count}] random forward/reverse", flush=True)

    (args.output_dir / "random_samples.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
