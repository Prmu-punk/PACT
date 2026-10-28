#!/usr/bin/env python3
"""Visualize one WAM one-step reconstruction and its IDM execution.

The upper panel is obtained from a trajectory window by adding flow-matching
noise at ``sigma`` and applying exactly one OpenWAM forward pass.  The lower
panel executes IDM actions inferred from the predicted video in the same
LIBERO initial state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# This directory contains ``queue.py`` for the training pipeline.  When this
# file is launched directly, Python puts the script directory before the
# standard library and torch then imports that local module by accident.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR in sys.path:
    sys.path.remove(_SCRIPT_DIR)

import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks/libero-plus"))


def _first_episode(root: Path) -> Path:
    candidates = sorted(root.glob("**/episode.json"))
    if not candidates:
        raise FileNotFoundError(f"no episode.json found under {root}")
    return candidates[0].parent


def _find_dataset_root(path: Path) -> Path:
    """Find the rollout root containing manifest.json from a root or episode path."""
    path = path.resolve()
    candidates = [path, *path.parents]
    for candidate in candidates:
        if (candidate / "manifest.json").is_file():
            return candidate
    raise FileNotFoundError(f"manifest.json not found at or above {path}")


def _rollout_sample(dataset_root: Path, episode_dir: Path, split: str, start: int = 0) -> dict:
    from openwam.model.consistency.data import RolloutDataset
    from openwam.dataloader.utils.normalization import apply_normalization
    from PIL import Image

    dataset = RolloutDataset(str(dataset_root), split=split, window_stride=1)
    target = str(episode_dir.relative_to(dataset_root))
    episode = next((item for item in dataset.episodes if item["path"] == target), None)
    if episode is None:
        raise KeyError(f"episode {target!r} is not a {split} episode in {dataset_root / 'manifest.json'}")
    if start < 0 or start >= int(episode["steps"]):
        raise IndexError(f"start {start} is outside episode with {episode['steps']} steps")
    folder = dataset.root / episode["path"]
    video = np.load(folder / "video.npy", mmap_mode="r")
    actions = np.load(folder / "actions.npy", mmap_mode="r")
    states = np.load(folder / "states.npy", mmap_mode="r")
    indices = start + np.arange(9) * 4
    frames = [Image.fromarray(video[min(i, episode["steps"])] ) for i in indices]
    n = min(32, episode["steps"] - start)
    native_actions = apply_normalization(actions[start : start + n], dataset.stats["eef"], "min-max")
    native_actions[:, 3:9] = actions[start : start + n, 3:9]
    state = apply_normalization(states[start], dataset.stats["eef_state"], "min-max")
    state[3:9] = states[start, 3:9]
    action = torch.zeros(32, 10)
    action[:n] = torch.from_numpy(native_actions.copy())
    mask = torch.zeros_like(action, dtype=torch.bool)
    mask[:n] = True
    proprio = torch.from_numpy(state.copy()).float()
    sample = {
        "video": frames, "prompt": episode["instruction"], "action": action,
        "action_mask": mask, "video_mask": torch.from_numpy(indices <= episode["steps"]),
        "proprio": proprio, "proprio_mask": torch.ones(1, 10, dtype=torch.bool),
        "success": episode["success"], "scene": episode["scene"],
        "episode": episode["path"], "start": start,
    }
    # The WAM checkpoint uses unified 80-D action/state slots; LIBERO occupies
    # the first ten slots in the saved rollout dataset.
    unified_action = torch.zeros(32, 80, dtype=torch.float32)
    unified_action[:, :10] = sample["action"]
    unified_proprio = torch.zeros(80, dtype=torch.float32)
    unified_proprio[:10] = sample["proprio"]
    unified_proprio_mask = torch.zeros(1, 80, dtype=torch.bool)
    unified_proprio_mask[:, :10] = True
    sample.update(action=unified_action, proprio=unified_proprio, proprio_mask=unified_proprio_mask)
    return sample


def _load_wam(checkpoint: Path, device: str):
    from openwam.deploy.model_loader import load_from_checkpoint_dir

    _, architecture = load_from_checkpoint_dir(
        str(checkpoint.parent), device=device, ckpt_name=checkpoint.name
    )
    architecture.init_training_schedulers(1000)
    architecture.eval()
    return architecture


def _one_step_prediction(architecture, sample: dict, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    inputs = architecture.prepare_inputs([sample])
    dtype = architecture.dtype
    video_clean_input = inputs["input_latents"].to(dtype=dtype, device=architecture.device)
    action_clean_input = inputs["actions"].to(dtype=dtype, device=architecture.device)
    generator = torch.Generator(device=architecture.device).manual_seed(1234)
    video_noise = torch.randn(video_clean_input.shape, generator=generator, device=architecture.device, dtype=dtype)
    action_noise = torch.randn(action_clean_input.shape, generator=generator, device=architecture.device, dtype=dtype)
    sigma_tensor = torch.full((1,), float(sigma), device=architecture.device, dtype=dtype)
    inputs["latents"] = (1.0 - sigma_tensor.view(1, 1, 1, 1, 1)) * video_clean_input + sigma_tensor.view(1, 1, 1, 1, 1) * video_noise
    if inputs.get("first_frame_latents") is not None:
        inputs["latents"][:, :, :1] = inputs["first_frame_latents"].to(dtype=dtype, device=architecture.device)
    noisy_actions = architecture.action_backbone.scheduler.add_noise(
        action_clean_input, action_noise, sigma_tensor.view(1, 1, 1)
    )
    timestep = sigma_tensor * float(architecture.video_backbone.scheduler.num_train_timesteps)
    forward_inputs = dict(inputs)
    for key in (
        "actions", "input_latents", "action_is_pad", "video_is_pad",
        "max_timestep_boundary", "min_timestep_boundary",
        "use_gradient_checkpointing", "use_gradient_checkpointing_offload",
    ):
        forward_inputs.pop(key, None)
    proprio = forward_inputs.pop("proprio", None)
    proprio_mask = forward_inputs.pop("proprio_mask", None)
    if proprio_mask is not None:
        forward_inputs["_proprio_sample_mask"] = proprio_mask
    with torch.inference_mode():
        video_velocity, action_velocity = architecture(
            noisy_actions,
            timestep,
            proprio=proprio,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
            timestep=timestep,
            **forward_inputs,
        )
    sigma_video = sigma_tensor.view(1, 1, 1, 1, 1)
    sigma_action = sigma_tensor.view(1, 1, 1)
    predicted_video_latents = inputs["latents"] - sigma_video * video_velocity
    if inputs.get("first_frame_latents") is not None:
        predicted_video_latents[:, :, :1] = inputs["first_frame_latents"].to(
            dtype=dtype, device=architecture.device
        )
    predicted_actions = noisy_actions - sigma_action * action_velocity
    decoded = architecture.video_backbone.decode_video(predicted_video_latents, tiled=False)
    frames = np.stack([np.asarray(frame.convert("RGB") if isinstance(frame, Image.Image) else frame) for frame in decoded[0:9]])
    return frames.astype(np.uint8), predicted_actions[0, :, :10].float().cpu().numpy()


def _load_idm(teacher: Path, dataset_root: Path, device: str):
    from openwam.model.consistency.data import LiberoConsistencyConfig, build_libero_dataset
    from openwam.model.consistency.features import build_feature_encoder
    from scripts.consistency.train import build_models

    checkpoint = torch.load(teacher, map_location="cpu", weights_only=False)
    saved = checkpoint["args"]
    models = build_models(argparse.Namespace(**saved), torch.device(device))
    models["idm"].load_state_dict(checkpoint["models"]["idm"])
    models["idm"].eval().requires_grad_(False)
    encoder = build_feature_encoder(
        saved["feature_backend"],
        model_path=saved["feature_model_path"],
        feature_dim=saved["feature_dim"],
        num_tokens=saved["num_tokens"],
        image_size=saved["feature_image_size"],
        device=torch.device(device),
    )
    dataset = build_libero_dataset(LiberoConsistencyConfig(dataset_dir=str(dataset_root)))
    return models["idm"], encoder, saved, dataset


def _idm_actions(predicted_frames: np.ndarray, first_frame: np.ndarray, bundle) -> np.ndarray:
    idm, encoder, saved, dataset = bundle
    pixels = [Image.fromarray(first_frame)] + [Image.fromarray(frame) for frame in predicted_frames[1:]]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = encoder(pixels).reshape(1, 9, saved["num_tokens"], saved["feature_dim"])[0]
        actions = idm(features[:-1], features[1:]).actions.reshape(-1, 10)
    # The teacher was trained on normalized native EEF10 actions.
    return dataset.unnormalize_action(actions.float().cpu().numpy()).astype(np.float32)


def _execute_idm(sim_python: str, episode: Path, actions: np.ndarray, output: Path) -> np.ndarray:
    record = json.loads((episode / "episode.json").read_text())
    with tempfile.TemporaryDirectory(prefix="wam_xt_idm_") as tmp:
        actions_path = Path(tmp) / "actions.npy"
        actions_path and np.save(actions_path, actions)
        command = [
            sim_python, str(Path(__file__).resolve()), "--sim",
            "--suite", record["suite"], "--scene", record["scene"],
            "--init-index", str(record["init_index"]), "--actions", str(actions_path),
            "--expected-frames", str(1 + len(actions) // 4),
        ]
        env = dict(os.environ)
        env.update(
            LIBERO_PLUS_PATH="/workspace/ly/LIBERO-plus",
            LIBERO_PLUS_CONFIG_ROOT=str(output.parent / "libero_config"),
            PYTHONPATH=f"{ROOT}:/workspace/ly/LIBERO-plus",
            MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
            LD_LIBRARY_PATH="/workspace/ly/libero_plus_env/egl/usr/lib/x86_64-linux-gnu:" + env.get("LD_LIBRARY_PATH", ""),
        )
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return np.load(actions_path.with_suffix(".frames.npy"))


def _full_episode_predictions(
    architecture,
    idm_bundle,
    dataset_root: Path,
    episode: Path,
    record: dict,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate all WAM/IDM chunks for one recorded episode.

    Each chunk is a fresh one-step WAM reconstruction from the recorded
    window at that action index.  The IDM actions are concatenated so the
    simulator can execute them continuously from one reset state.
    """
    predicted_chunks = []
    idm_chunks = []
    usable_counts = []
    steps = int(record["steps"])
    for start in range(0, steps, 32):
        count = min(32, steps - start)
        usable = (count // 4) * 4
        if usable == 0:
            continue
        sample = _rollout_sample(dataset_root, episode, record["split"], start=start)
        predicted, _ = _one_step_prediction(architecture, sample, sigma)
        first = np.asarray(sample["video"][0])
        idm = _idm_actions(predicted, first, idm_bundle)[:usable]
        predicted_chunks.append(predicted[: usable // 4 + 1])
        idm_chunks.append(idm)
        usable_counts.append(usable)

    if not predicted_chunks:
        raise ValueError(f"episode has no complete 4-step visualization window: {episode}")
    predicted = np.concatenate(
        [predicted_chunks[0], *[chunk[1:] for chunk in predicted_chunks[1:]]], axis=0
    )
    return predicted, np.concatenate(idm_chunks, axis=0), np.asarray(usable_counts, dtype=np.int64)


def _simulator(args):
    import yaml
    from benchmarks.utils import resize_for_lshape_slot
    from openwam2libero_interface import native_eef10_to_libero7d
    from single_eval import _make_env_with_randomization_retries, _write_libero_config
    os.environ["LIBERO_PLUS_PATH"] = "/workspace/ly/LIBERO-plus"
    os.environ["LIBERO_PLUS_CONFIG_ROOT"] = str(Path(os.environ["LIBERO_PLUS_CONFIG_ROOT"]))
    _write_libero_config()
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_id = suite.get_task_names().index(args.scene)
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    env = _make_env_with_randomization_retries(task, {})
    try:
        env.reset()
        obs = env.set_init_state(init_states[int(args.init_index) % len(init_states)])
        for _ in range(30):
            obs, _, _, _ = env.step(np.zeros(7, dtype=np.float32))

        def frame(value):
            canvas = np.zeros((384, 320, 3), dtype=np.uint8)
            head = np.asarray(value["agentview_image"])[::-1, ::-1]
            wrist = np.asarray(value["robot0_eye_in_hand_image"])[::-1, ::-1]
            canvas[:256] = resize_for_lshape_slot(head, "head_camera")
            canvas[256:, :160] = resize_for_lshape_slot(wrist, "left_wrist_camera")
            return canvas

        actions = np.load(args.actions)
        expected_frames = int(args.expected_frames or (1 + len(actions) // 4))
        frames = [frame(obs)]
        for index, action in enumerate(actions):
            # IDM predicts OpenWAM's native EEF10 contract; LIBERO's
            # controller consumes delta-xyz + axis-angle + gripper (7D).
            command = native_eef10_to_libero7d(np.asarray(action, dtype=np.float32))
            obs, _, done, _ = env.step(command)
            if (index + 1) % 4 == 0:
                frames.append(frame(obs))
            if done and len(frames) < expected_frames:
                frames.extend([frames[-1]] * (expected_frames - len(frames)))
                break
        frames = np.asarray(frames[:expected_frames])
        if len(frames) < expected_frames:
            frames = np.concatenate([frames, np.repeat(frames[-1:], expected_frames - len(frames), axis=0)], axis=0)
        np.save(Path(args.actions).with_suffix(".frames.npy"), frames)
    finally:
        env.close()


def _write_video(path: Path, predicted: np.ndarray, executed: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, (top, bottom) in enumerate(zip(predicted, executed)):
        canvas = Image.new("RGB", (320, 768), "black")
        canvas.paste(Image.fromarray(top), (0, 0))
        canvas.paste(Image.fromarray(bottom), (0, 384))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, 105, 20), fill="black")
        draw.rectangle((0, 384, 105, 404), fill="black")
        draw.text((4, 3), f"WAM x_t -> x_0  {index}", fill="white")
        draw.text((4, 387), f"IDM execution  {index}", fill="white")
        frames.append(np.asarray(canvas))
    imageio.mimsave(path, frames, fps=5, codec="libx264", quality=8, macro_block_size=16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-dir", type=Path, default=ROOT / "outputs/consistency/ood/round_001/data")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Sim-LIBERO/checkpoint_step_10690.safetensors")
    parser.add_argument("--teacher", type=Path, default=ROOT / "outputs/consistency/ood/round_001/teacher/checkpoint_latest.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/consistency/visual_xt_idm.mp4")
    parser.add_argument("--sigma", type=float, default=0.4)
    parser.add_argument("--full-episode", action="store_true", help="process every 32-action chunk in the episode")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sim-python", default="/workspace/ly/libero_plus_env/bin/python")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--suite")
    parser.add_argument("--scene")
    parser.add_argument("--init-index", type=int, default=0)
    parser.add_argument("--actions")
    parser.add_argument("--expected-frames", type=int)
    args = parser.parse_args()
    if args.sim:
        _simulator(args)
        return
    dataset_root = _find_dataset_root(args.episode_dir)
    requested_episode = args.episode_dir.resolve()
    episode = requested_episode if (requested_episode / "episode.json").is_file() else _first_episode(dataset_root)
    record = json.loads((episode / "episode.json").read_text())
    architecture = _load_wam(args.checkpoint, args.device)
    idm_bundle = _load_idm(args.teacher, dataset_root, args.device)
    if args.full_episode:
        predicted, idm_actions, usable_counts = _full_episode_predictions(
            architecture, idm_bundle, dataset_root, episode, record, args.sigma
        )
    else:
        sample = _rollout_sample(dataset_root, episode, record["split"])
        predicted, _ = _one_step_prediction(architecture, sample, args.sigma)
        first = np.asarray(sample["video"][0])
        idm_actions = _idm_actions(predicted, first, idm_bundle)
        usable_counts = np.asarray([32], dtype=np.int64)
    executed = _execute_idm(args.sim_python, episode, idm_actions, args.output)
    if len(executed) != len(predicted):
        raise RuntimeError(
            f"WAM/IDM frame count mismatch: predicted={len(predicted)}, executed={len(executed)}, "
            f"usable_counts={usable_counts.tolist()}"
        )
    _write_video(args.output, predicted, executed)
    print(json.dumps({
        "episode": str(episode), "scene": record["scene"], "sigma": args.sigma,
        "full_episode": args.full_episode, "chunks": len(usable_counts),
        "usable_actions": int(usable_counts.sum()), "output": str(args.output),
        "frames": len(predicted),
    }, indent=2))


if __name__ == "__main__":
    main()
