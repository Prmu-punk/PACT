from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks/libero"))
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def simulator(args):
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    from single_eval import _write_libero_config
    from benchmarks.utils import libero_obs_to_eef10, resize_for_lshape_slot

    _write_libero_config()
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import libero.libero.envs.env_wrapper as env_wrapper

    motion_blur = env_wrapper.motion_blur

    def safe_motion_blur(image, severity=1):
        try:
            return motion_blur(image, severity)
        except ImportError:
            return np.asarray(image)

    env_wrapper.motion_blur = safe_motion_blur

    scene_plan = json.loads(Path(args.scene_plan).read_text()) if args.scene_plan else None
    if scene_plan is not None and args.scene_split:
        scene_plan = [scene for scene in scene_plan if scene.get("split") == args.scene_split]

    def observation(obs):
        canvas = Image.new("RGB", (320, 384))
        for key, slot, xy in (
            ("agentview_image", "head_camera", (0, 0)),
            ("robot0_eye_in_hand_image", "left_wrist_camera", (0, 256)),
        ):
            canvas.paste(Image.fromarray(resize_for_lshape_slot(obs[key][::-1, ::-1], slot)), xy)
        state = libero_obs_to_eef10(obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"])
        return {"image": np.asarray(canvas), "proprio": state}

    def cameras(env, enabled):
        for name, observable in env.env._observables.items():
            if name.endswith("_image") or name.endswith("_depth"):
                observable.set_enabled(enabled)

    def execute(env, actions):
        frames, success = [], False
        for step, action in enumerate(actions, 1):
            cameras(env, step % 4 == 0 or os.environ.get("CONSISTENCY_KEEP_CAMERAS") == "1")
            obs, _, done, _ = env.step(action)
            success |= bool(done)
            if step % 4 == 0:
                env._update_observables(force=True)
                obs = env.env._get_observations()
                frames.append(observation(obs)["image"])
        cameras(env, True)
        return dict(observation(obs), frames=np.stack(frames), success=success, end_state=env.get_sim_state().copy())

    def restore(actions):
        main.env.deterministic_reset = True
        main.env.reset()
        main.env.deterministic_reset = False
        main.set_init_state(initial)
        main.env.robots[0].gripper.current_action = initial_gripper.copy()
        cameras(main, True)
        for action in actions:
            main.step(action)

    main = None
    while True:
        command = pickle.load(sys.stdin.buffer)
        if command[0] == "close":
            break
        if command[0] == "reset":
            if main is not None:
                main.close()
            task_index = command[1]
            initial_state_index = command[2] if len(command) > 2 else args.initial_state_index
            if scene_plan is None:
                suite_name = SUITES[task_index // 10]
                initial_paths = sorted((Path(get_libero_path("init_states")) / suite_name).glob("*.pruned_init"))
                assert len(initial_paths) == 10, (suite_name, len(initial_paths))
                initial_path = initial_paths[task_index % 10]
                task_name = initial_path.name.removesuffix(".pruned_init")
                task = benchmark.Task(
                    task_name,
                    benchmark.grab_language_from_filename(suite_name, task_name + ".bddl"),
                    "Libero",
                    suite_name,
                    task_name + ".bddl",
                    initial_path.name,
                )
                initial = torch.load(initial_path, weights_only=False)[0]
            else:
                scene = scene_plan[task_index]
                suite_name = scene["suite"]
                suite = benchmark.get_benchmark_dict()[suite_name]()
                scene_id = suite.get_task_names().index(scene["name"])
                task = suite.get_task(scene_id)
                initial_states = suite.get_task_init_states(scene_id)
                initial = initial_states[initial_state_index % len(initial_states)]
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            kwargs = dict(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256, render_gpu_device_id=0)
            np.random.seed(args.seed)
            main = OffScreenRenderEnv(**kwargs)
            main.seed(args.seed)
            main.reset()
            xml = main.env.sim.model.get_xml()
            main.reset_from_xml_string(xml)
            main.set_init_state(initial)
            initial_gripper = main.env.robots[0].gripper.current_action.copy()
            prefix = [np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32) for _ in range(30)]
            for action in prefix:
                obs, _, _, _ = main.step(action)
            branched = False
            reply = dict(observation(obs), task=task.name, prompt=task.language, suite=suite_name)
        elif command[0] == "main":
            if branched:
                restore(prefix)
                assert np.max(np.abs(main.get_sim_state() - main_end_state)) < 1e-8
            start_state = main.get_sim_state().copy()
            start_prefix = len(prefix)
            reply = execute(main, command[1])
            main_end_state = main.get_sim_state().copy()
            prefix.extend(command[1])
            reply["start_state"] = start_state
        elif command[0] == "branch":
            # Replay also restores controller / gripper history, not just MuJoCo qpos.
            restore(prefix[:start_prefix])
            error = float(np.max(np.abs(main.get_sim_state() - start_state)))
            if error > 1e-8:
                raise RuntimeError(f"branch start differs from WAM state: {error}")
            reply = execute(main, command[1])
            reply["start_state_max_error"] = error
            branched = True
        else:
            raise ValueError(command[0])
        pickle.dump(reply, output, protocol=4)
        output.flush()
    if main is not None:
        main.close()


def feature_metrics(prediction, target):
    import torch.nn.functional as F

    distances = {
        "cosine": 1 - F.cosine_similarity(prediction.float(), target.float(), dim=-1),
        "mse": (prediction.float() - target.float()).square().mean(-1),
    }
    result = {}
    for name, distance in distances.items():
        grid = distance.reshape(-1, 16, 16)
        # Exclude the patch row crossing the head/wrist boundary and black padding.
        head = grid[:, :10].mean((1, 2))
        wrist = grid[:, 11:, :8].mean((1, 2))
        for region, values in (("head", head), ("wrist", wrist), ("mean", (head + wrist) / 2)):
            result[f"{name}_{region}"] = values.cpu().tolist()
    return result


def summarize(output):
    tasks = [json.loads(path.read_text()) for path in sorted(output.glob("task_*.json"))]
    rows = []
    for task in tasks:
        metrics = {}
        for method in ("wam", "fdm", "idm"):
            for metric in task["chunks"][0]["metrics"][method]:
                values = [v for chunk in task["chunks"] for v in chunk["metrics"][method][metric]]
                metrics[f"{method}/{metric}"] = float(np.mean(values))
        rows.append(dict(task=task["task"], suite=task["suite"], success=task["success"], metrics=metrics))
    result = {"completed": len(rows), "tasks": rows}
    if rows:
        result["task_mean"] = {key: float(np.mean([row["metrics"][key] for row in rows])) for key in rows[0]["metrics"]}
        result["wam_successes"] = sum(row["success"] for row in rows)
        result["render_repeat_check"] = dict(
            state_max_error=max(task["render_repeat_check"]["state_max_error"] for task in tasks),
            pixel_mae=float(np.mean([task["render_repeat_check"]["pixel_mae"] for task in tasks])),
            cosine_mean=float(np.mean([np.mean(task["render_repeat_check"]["metrics"]["cosine_mean"]) for task in tasks])))
        result["by_suite"] = {}
        for suite in SUITES:
            selected = [row for row in rows if row["suite"] == suite]
            if selected:
                result["by_suite"][suite] = dict(completed=len(selected), successes=sum(row["success"] for row in selected),
                    metrics={key: float(np.mean([row["metrics"][key] for row in selected])) for key in result["task_mean"]})
        result["by_horizon"] = {}
        for horizon in range(8):
            result["by_horizon"][str((horizon + 1) * 4)] = {}
            for key in result["task_mean"]:
                method, metric = key.split("/")
                task_means = [np.mean([chunk["metrics"][method][metric][horizon] for chunk in task["chunks"]
                                      if len(chunk["frame_steps"]) > horizon]) for task in tasks]
                result["by_horizon"][str((horizon + 1) * 4)][key] = float(np.mean(task_means))
    return result


def evaluate(args):
    import torch
    from omegaconf import OmegaConf
    from openwam.deploy.server import build_server_from_config
    from openwam.model.consistency.data import LiberoConsistencyConfig, build_libero_dataset
    from openwam.model.consistency.features import build_feature_encoder
    from openwam.dataloader.utils.libero_conversion import axis_angle_to_rot6d
    from openwam2libero_interface import native_eef10_to_libero7d
    from scripts.consistency.train import build_models

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    print(f"LOAD_MODELS wam={args.wam_checkpoint} consistency={args.consistency_checkpoint}", flush=True)
    checkpoint = torch.load(args.consistency_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    saved = checkpoint["args"]
    models = build_models(argparse.Namespace(**saved), device)
    for name, model in models.items():
        model.load_state_dict(checkpoint["models"][name])
        model.eval().requires_grad_(False)
    del checkpoint
    encoder = build_feature_encoder(
        saved["feature_backend"], model_path=args.feature_model_path,
        feature_dim=saved["feature_dim"], num_tokens=saved["num_tokens"],
        image_size=saved["feature_image_size"], device=device,
    )
    dataset = build_libero_dataset(LiberoConsistencyConfig(args.dataset_dir))
    cfg = OmegaConf.load(ROOT / "configs/deploy.yaml")
    cfg.optimization.decode_video = True
    cfg.optimization.compile.enabled = False
    cfg.optimization.dit_cache.enabled = False
    server = build_server_from_config(cfg, str(Path(args.wam_checkpoint).parent), device=str(device),
                                      ckpt_name=Path(args.wam_checkpoint).name)
    server.engine.architecture.eval()
    prediction_latents = None
    decode = server.engine.architecture.video_backbone.decode_video

    def capture_latents(latents, *positional, **kwargs):
        nonlocal prediction_latents
        prediction_latents = latents.detach().cpu()
        return decode(latents, *positional, **kwargs)

    if not args.visualize:
        server.engine.architecture.video_backbone.decode_video = capture_latents
    print("MODELS_READY", flush=True)
    if args.visualize:
        from scripts.consistency.visualize import replay

        replay(args.output, server.engine, models, encoder, dataset)
        return
    scene_plan = json.loads(Path(args.scene_plan).read_text()) if args.scene_plan else None
    if scene_plan is not None and args.scene_split:
        scene_plan = [scene for scene in scene_plan if scene.get("split") == args.scene_split]
    task_count = len(scene_plan) if scene_plan is not None else 40
    env = os.environ.copy()
    env.update(PYTHONPATH=f"{ROOT}:/workspace/ly/LIBERO-plus", LIBERO_PATH="/workspace/ly/LIBERO-plus",
               CUDA_VISIBLE_DEVICES="0", MUJOCO_EGL_DEVICE_ID="0",
               LIBERO_CONFIG_ROOT=str(args.output / f"sim_config_{args.worker}"), MUJOCO_GL="egl",
               PYOPENGL_PLATFORM="egl", LD_LIBRARY_PATH="/workspace/ly/libero_plus_env/egl/usr/lib/x86_64-linux-gnu:" + env.get("LD_LIBRARY_PATH", ""))
    if scene_plan is not None:
        env.update(
            LIBERO_PLUS_PATH="/workspace/ly/LIBERO-plus",
            LIBERO_PLUS_CONFIG_ROOT=str(args.output / f"plus_config_{args.worker}"),
        )
    simulator_command = [args.sim_python, "-u", __file__, "--sim", "--seed", str(args.seed)]
    if args.scene_plan:
        simulator_command.extend(["--scene-plan", str(Path(args.scene_plan).resolve()), "--initial-state-index", str(args.initial_state_index)])
    if args.scene_split:
        simulator_command.extend(["--scene-split", args.scene_split])
    process = subprocess.Popen(simulator_command,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def call(command):
        pickle.dump(command, process.stdin, protocol=4)
        process.stdin.flush()
        return pickle.load(process.stdout)

    def encode(images):
        return encoder([Image.fromarray(image) for image in images])

    manifest = dict(wam_checkpoint=args.wam_checkpoint, consistency_checkpoint=args.consistency_checkpoint,
                    seed=args.seed, initial_state_index=args.initial_state_index, suites=SUITES,
                    tasks_per_suite=10 if scene_plan is None else None, scene_plan=args.scene_plan,
                    scene_split=args.scene_split,
                    denoise_steps=10, action_horizon=32, video_stride=4, camera_resolution=256,
                    max_steps=args.max_steps or {suite: 700 if suite == "libero_10" else 600 for suite in SUITES},
                    prefix="real input frame", fdm="recursive rollout from real chunk-start feature using WAM actions", idm="reset at every WAM chunk",
                    render_context="one environment / renderer; deterministic prefix replay for both branches",
                    region_masks="16x16: head rows 0:10; wrist rows 11:16 cols 0:8; equal region weighting",
                    storage="actions, states, metrics; temporary lossless RGB / prediction latent cache for visual verification")
    manifest_path = args.output / f"manifest_{args.worker}.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == json.loads(json.dumps(manifest)), "resume configuration differs"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    try:
        task_indices = args.tasks if args.tasks is not None else range(args.worker, task_count, args.workers)
        for task_index in task_indices:
            destination = args.output / f"task_{task_index:02d}.json"
            if destination.exists():
                continue
            started = time.monotonic()
            current = call(("reset", task_index))
            record = {key: current[key] for key in ("task", "prompt", "suite")}
            record.update(task_index=task_index, chunks=[], success=False)
            max_steps = args.max_steps or (700 if current["suite"] == "libero_10" else 600)
            print(f"TASK_START {task_index} {record['task']}", flush=True)
            with torch.inference_mode():
                for start in range(0, max_steps, 32):
                    tick = time.monotonic()
                    result = server.engine.generate(dict(prompt=current["prompt"], first_frame_image=[Image.fromarray(current["image"])],
                                                         proprio=current["proprio"], seed=args.seed, tiled=False))
                    count = min(32, max_steps - start) // 4 * 4
                    n = count // 4
                    predicted = np.stack([np.asarray(frame) for frame in result["video"]])
                    assert predicted.shape == (9, 384, 320, 3), predicted.shape
                    assert result["actions"].shape == (32, 10), result["actions"].shape
                    actions = np.stack([native_eef10_to_libero7d(a) for a in result["actions"][:count]])
                    actual = call(("main", actions))
                    repeat = call(("branch", actions)) if start == 0 else None
                    if repeat is not None:
                        assert np.max(np.abs(repeat["end_state"] - actual["end_state"])) < 1e-8
                        np.testing.assert_array_equal(repeat["frames"], actual["frames"])
                    raw = np.concatenate((actions[:, :3], axis_angle_to_rot6d(actions[:, 3:6]), -actions[:, 6:7]), axis=-1)
                    normalized = torch.from_numpy(dataset._normalize_array(raw)).to(device).reshape(n, 4, 10)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        real_z = encode(np.concatenate((current["image"][None], actual["frames"])))
                        predicted_z = encode(predicted[1:n + 1])
                        video_z = torch.cat((real_z[:1], predicted_z))
                        fdm_steps = []
                        fdm_current = real_z[:1]
                        for action_chunk in normalized.split(1, dim=0):
                            fdm_current = models["fdm"](fdm_current, action_chunk).predicted_features
                            fdm_steps.append(fdm_current)
                        fdm_z = torch.cat(fdm_steps, dim=0)
                        idm_actions = models["idm"](video_z[:-1], video_z[1:]).actions.float().cpu().numpy().reshape(count, 10)
                    idm_raw = dataset.unnormalize_action(idm_actions)
                    idm_commands = np.stack([native_eef10_to_libero7d(a) for a in idm_raw])
                    branch = call(("branch", idm_commands))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        branch_z = encode(branch["frames"])
                        if repeat is not None:
                            repeat_z = encode(repeat["frames"])
                    if repeat is not None:
                        record["render_repeat_check"] = dict(
                            state_max_error=float(np.max(np.abs(repeat["end_state"] - actual["end_state"]))),
                            pixel_mae=float(np.abs(repeat["frames"].astype(float) - actual["frames"]).mean()),
                            metrics=feature_metrics(repeat_z, real_z[1:]))
                    metrics = {
                        "wam": feature_metrics(predicted_z, real_z[1:]),
                        "fdm": feature_metrics(fdm_z, real_z[1:]),
                        "idm": feature_metrics(branch_z, predicted_z),
                    }
                    latent_dir = args.output / "predictions"
                    latent_dir.mkdir(exist_ok=True)
                    torch.save(prediction_latents, latent_dir / f"task_{task_index:02d}_step_{start:04d}.pt")
                    np.savez_compressed(latent_dir / f"task_{task_index:02d}_step_{start:04d}.npz",
                                        current=current["image"], actual=actual["frames"], idm=branch["frames"])
                    record["chunks"].append(dict(start_step=start, frame_steps=list(range(start + 4, start + count + 1, 4)),
                        metrics=metrics, wam_actions=actions.tolist(), idm_actions=idm_commands.tolist(),
                        input_hash=hashlib.sha256(current["image"].tobytes()).hexdigest(),
                        predicted_hash=hashlib.sha256(predicted[1:n + 1].tobytes()).hexdigest(),
                        actual_hash=hashlib.sha256(actual["frames"].tobytes()).hexdigest(),
                        idm_hash=hashlib.sha256(branch["frames"].tobytes()).hexdigest(),
                        sim_start=actual["start_state"].tolist(), branch_start_error=branch["start_state_max_error"],
                        wam_success=actual["success"], idm_chunk_success=branch["success"], seconds=time.monotonic() - tick))
                    record["success"] |= actual["success"]
                    current.update(image=actual["image"], proprio=actual["proprio"])
                    print(f"CHUNK task={task_index} step={start + count} seconds={time.monotonic() - tick:.2f} success={record['success']}", flush=True)
                    if record["success"]:
                        break
            record["seconds"] = time.monotonic() - started
            temporary = destination.with_suffix(".partial")
            temporary.write_text(json.dumps(record, separators=(",", ":"), allow_nan=False))
            temporary.replace(destination)
            print(f"TASK_DONE {task_index} seconds={record['seconds']:.2f}", flush=True)
            if args.one_task:
                break
    finally:
        if process.poll() is None:
            pickle.dump(("close",), process.stdin, protocol=4)
            process.stdin.flush()
        process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tasks", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scene-plan")
    parser.add_argument("--scene-split", choices=("train", "val", "test"))
    parser.add_argument("--initial-state-index", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--one-task", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/consistency/rollout_40")
    parser.add_argument("--wam-checkpoint", default=str(ROOT / "assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Sim-LIBERO/checkpoint_step_10690.safetensors"))
    parser.add_argument("--consistency-checkpoint", default=str(ROOT / "outputs/consistency/libero_episode/checkpoint_best.pt"))
    parser.add_argument("--dataset-dir", default=str(ROOT / "data/libero_openwam_alpha"))
    parser.add_argument("--feature-model-path", default=str(ROOT / "assets/visual_encoder_ckpt/dinov3-vitb16-pretrain-lvd1689m"))
    parser.add_argument("--sim-python", default="/workspace/ly/libero_plus_env/bin/python")
    args = parser.parse_args()
    if args.sim:
        simulator(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        result = summarize(args.output)
        (args.output / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
