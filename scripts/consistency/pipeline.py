from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import zip_longest
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks/libero-plus"))
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _simulation_state_is_finite(env) -> bool:
    sim = getattr(env, "sim", None)
    if sim is None or getattr(sim, "data", None) is None:
        return True
    return bool(np.isfinite(sim.data.qpos).all() and np.isfinite(sim.data.qvel).all())


def trial_ids(config, split):
    configured = config.get("trial_indices")
    if configured is not None:
        return [int(trial) for trial in configured]
    return list(range(config["episodes"][split]))


def selected_scene(config, scene, evaluate):
    if evaluate and config.get("evaluation_splits") is not None:
        return scene["split"] in set(config["evaluation_splits"])
    return (scene["split"] == "test") == evaluate


def select_scenes(config, round_index):
    root = Path(config["libero_plus"]) / "libero/libero"
    classification = json.loads((root / "benchmark/task_classification.json").read_text())
    split_rng = random.Random(config["seed"])
    rng = random.Random(config["seed"] + round_index)
    plan = []
    for suite in SUITES:
        bases = sorted(path.stem for path in (root / "init_files" / suite).glob("*.pruned_init"))
        selected = set(rng.sample(bases, config["tasks_per_suite"]))
        for base in bases:
            candidates = sorted(
                (item for item in classification[suite] if item["name"].startswith(base + "_")),
                key=lambda item: item["name"],
            )
            split_rng.shuffle(candidates)
            n_val, n_test = config["scenes"]["val"], config["scenes"]["test"]
            pools = {
                "val": candidates[:n_val],
                "test": candidates[n_val : n_val + n_test],
                "train": candidates[n_val + n_test :],
            }
            if base not in selected:
                continue
            pools["train"] = rng.sample(pools["train"], config["scenes"]["train"])
            for split, scenes in pools.items():
                for scene in scenes:
                    plan.append({"suite": suite, "base": base, "name": scene["name"], "split": split})
    return plan


def configure_corruptions():
    from libero.libero.envs import env_wrapper
    from numba import njit

    @njit(cache=True)
    def shuffle(image, shifts, delta):
        for iteration in range(shifts.shape[0]):
            for i in range(shifts.shape[1]):
                h = image.shape[0] - delta - i
                for j in range(shifts.shape[2]):
                    w = image.shape[1] - delta - j
                    dx, dy = shifts[iteration, i, j]
                    for channel in range(image.shape[2]):
                        # Preserve LIBERO's view-based tuple assignment.
                        image[h, w, channel] = image[h + dy, w + dx, channel]

    def glass_blur(image, severity=1):
        sigma, delta, iterations = [
            (.5, 1, 3), (.7, 1, 3), (.9, 2, 3), (1., 2, 2), (1.1, 3, 2),
            (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1),
        ][severity - 1]
        image = np.uint8(env_wrapper.gaussian(np.array(image) / 255., sigma=sigma, channel_axis=-1) * 255)
        shifts = np.random.randint(-delta, delta, size=(iterations, image.shape[0] - 2 * delta,
                                                       image.shape[1] - 2 * delta, 2))
        shuffle(image, shifts, delta)
        return np.clip(env_wrapper.gaussian(image / 255., sigma=sigma, channel_axis=-1), 0, 1) * 255

    env_wrapper.glass_blur = glass_blur

    @njit(cache=True)
    def zoom(image, factors):
        height, width, channels = image.shape
        output = np.zeros_like(image)
        for factor in factors:
            crop = int(np.ceil(height / factor))
            top = (height - crop) // 2
            enlarged = int(round(crop * factor))
            trim = (enlarged - height) // 2
            ratio = (crop - 1) / (enlarged - 1)
            for y in range(height):
                sy = (y + trim) * ratio
                iy = int(np.floor(sy))
                wy = 1 - (sy - iy)
                fy = 1 - wy
                for x in range(width):
                    sx = (x + trim) * ratio
                    ix = int(np.floor(sx))
                    wx = 1 - (sx - ix)
                    fx = 1 - wx
                    for channel in range(channels):
                        value = 0.
                        for dy in range(2):
                            for dx in range(2):
                                yy = min(iy + dy, crop - 1) + top
                                xx = min(ix + dx, crop - 1) + top
                                term = float(image[yy, xx, channel]) * (wy if dy == 0 else fy)
                                term *= wx if dx == 0 else fx
                                value += term
                        # Match scipy's float32 rounding separately at every zoom.
                        output[y, x, channel] += np.float32(value)
        return (image + output) / (len(factors) + 1)

    def zoom_blur(image, severity=1):
        factors = [
            np.arange(1, 1.11, .01), np.arange(1, 1.16, .01), np.arange(1, 1.21, .02),
            np.arange(1, 1.26, .02), np.arange(1, 1.31, .03), np.arange(1, 1.36, .01),
            np.arange(1, 1.41, .01), np.arange(1, 1.46, .02), np.arange(1, 1.51, .02),
            np.arange(1, 1.56, .03),
        ][severity - 1]
        image = (np.array(image) / 255.).astype(np.float32)
        return np.clip(zoom(image, factors), 0, 1) * 255

    env_wrapper.zoom_blur = zoom_blur

    use_wand = True
    try:
        from wand.api import library as wandlibrary
        wandlibrary.MagickMotionBlurImage
    except (AttributeError, ImportError, OSError):
        use_wand = False

    if not use_wand:
        import cv2

        def motion_blur(image, severity):
            radius = [5, 8, 10, 12, 15, 18, 20, 25, 30, 35][severity - 1]
            size = 2 * radius + 1
            kernel = np.zeros((size, size), dtype=np.float32)
            angle = np.random.uniform(-45, 45)
            center = radius, radius
            radians = np.deg2rad(angle)
            endpoint = (
                int(center[0] + radius * np.cos(radians)),
                int(center[1] + radius * np.sin(radians)),
            )
            cv2.line(kernel, center, endpoint, 1, 1)
            kernel /= kernel.sum()
            return cv2.filter2D(np.asarray(image), -1, kernel)

        env_wrapper.motion_blur = motion_blur


def collect(config, round_dir, checkpoint, *, evaluate=False):
    import torch
    from openwam2libero_interface import OpenWAMLiberoPolicy
    from scipy.spatial.transform import Rotation
    from single_eval import _make_env_with_randomization_retries, _write_libero_config

    from benchmarks.utils import resize_for_lshape_slot

    os.environ["LIBERO_PLUS_PATH"] = config["libero_plus"]
    os.environ["LIBERO_PLUS_CONFIG_ROOT"] = str(round_dir / "workers" / str(config["worker_id"]) / "libero_config")
    _write_libero_config()
    from libero.libero import benchmark

    configure_corruptions()

    plan = json.loads((round_dir / "scenes.json").read_text())
    output = round_dir / ("test" if evaluate else "data")
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = config["checkpoint_sha256"]
    scenes = [plan[index] for index in config["scene_indices"]]
    policy = OpenWAMLiberoPolicy(port=config["port"], request_timeout=600)
    suites = {}
    try:
        for scene in scenes:
            if scene["suite"] not in suites:
                suites[scene["suite"]] = benchmark.get_benchmark_dict()[scene["suite"]]()
            suite = suites[scene["suite"]]
            task_id = suite.get_task_names().index(scene["name"])
            task = suite.get_task(task_id)
            init_states = suite.get_task_init_states(task_id)
            scene_seed = int.from_bytes(
                hashlib.sha256((scene["suite"] + "/" + scene["name"]).encode()).digest()[:4], "big"
            )
            trial_indices = trial_ids(config, scene["split"])
            for trial in trial_indices:
                folder = output / scene["suite"] / scene["name"] / f"episode_{trial:03d}"
                record_path = folder / "episode.json"
                if record_path.is_file():
                    record = json.loads(record_path.read_text())
                    if record["checkpoint_sha256"] != fingerprint:
                        raise ValueError(f"{folder} was collected by another policy")
                    continue
                seed = (config["seed"] + scene_seed + trial) % (2**31)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                env = _make_env_with_randomization_retries(task, {})
                try:
                    env.reset()
                    obs = env.set_init_state(init_states[trial % len(init_states)])
                    for _ in range(config["settle_steps"]):
                        obs, _, _, _ = env.step(np.zeros(7))
                    policy.reset(seed=seed)
                    frames, states, actions = [], [], []

                    def observe():
                        if not evaluate:
                            canvas = np.zeros((384, 320, 3), dtype=np.uint8)
                            canvas[:256] = resize_for_lshape_slot(policy._image(obs, "agentview_image"), "head_camera")
                            canvas[256:, :160] = resize_for_lshape_slot(
                                policy._image(obs, "robot0_eye_in_hand_image"), "left_wrist_camera"
                            )
                            frames.append(canvas)
                            states.append(policy._state(obs))

                    observe()
                    success = False
                    for step in range(config["max_steps"][scene["suite"]]):
                        action = policy.act(obs, env.language_instruction)
                        obs, _, done, _ = env.step(action)
                        if not _simulation_state_is_finite(env):
                            done = True
                        actions.append(action)
                        observe()
                        success = bool(env.check_success())
                        if success or done:
                            break
                    folder.mkdir(parents=True, exist_ok=True)
                    if not evaluate:
                        commands = np.asarray(actions, dtype=np.float32)
                        matrices = Rotation.from_rotvec(commands[:, 3:6]).as_matrix()
                        native = np.concatenate(
                            (commands[:, :3], matrices[:, :, 0], matrices[:, :, 1], -commands[:, 6:7]), axis=1
                        ).astype(np.float32)
                        np.save(folder / "video.npy", np.asarray(frames))
                        np.save(folder / "actions.npy", native)
                        np.save(folder / "states.npy", np.asarray(states, dtype=np.float32))
                    record = dict(
                        scene=scene["name"],
                        suite=scene["suite"],
                        base=scene["base"],
                        split=scene["split"],
                        instruction=env.language_instruction,
                        path=str(folder.relative_to(output)),
                        trial=trial,
                        init_index=trial % len(init_states),
                        seed=seed,
                        success=success,
                        steps=len(actions),
                        termination="success" if success else "done" if done else "timeout",
                        checkpoint=str(Path(checkpoint).resolve()),
                        checkpoint_sha256=fingerprint,
                        policy_train=False,
                    )
                    save_json(record_path, record)
                    print(json.dumps(record), flush=True)
                finally:
                    env.close()
    finally:
        policy.close()


def finish_collection(config, round_dir, evaluate):
    plan = json.loads((round_dir / "scenes.json").read_text())
    scenes = [s for s in plan if selected_scene(config, s, evaluate)]
    output = round_dir / ("test" if evaluate else "data")
    records = [
        json.loads((output / scene["suite"] / scene["name"] / f"episode_{trial:03d}" / "episode.json").read_text())
        for scene in scenes
        for trial in trial_ids(config, scene["split"])
    ]
    if evaluate:
        save_json(
            output / "results.json",
            {
                "episodes": records,
                "success_rate": np.mean([e["success"] for e in records]),
                "successes": sum(e["success"] for e in records),
                "total": len(records),
            },
        )
    else:
        rng = random.Random(config["seed"])
        for scene in scenes:
            if scene["split"] != "train":
                continue
            groups = [
                [
                    e
                    for e in records
                    if e["scene"] == scene["name"] and e["suite"] == scene["suite"] and e["success"] == success
                ]
                for success in (True, False)
            ]
            for group in groups:
                rng.shuffle(group)
            chosen = []
            while len(chosen) < config["policy_episodes_per_scene"] and any(groups):
                for group in groups:
                    if group and len(chosen) < config["policy_episodes_per_scene"]:
                        chosen.append(group.pop())
            for record in chosen:
                record["policy_train"] = True
        shutil.copy2(config["normalization_stats"], output / "normalization_stats.npy")
        save_json(
            output / "manifest.json",
            {"scenes": plan, "episodes": records, "video_stride": 4, "action_horizon": 32, "control_hz": 20},
        )


def serve_worker(config, round_dir, checkpoint, evaluate):
    from benchmarks.utils import WSPolicyClient

    checkpoint = Path(checkpoint).resolve()
    token = os.urandom(16).hex()
    server_gpu = int(config.get("server_gpu", config["gpu"]))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(server_gpu),
        CUDA_HOME=config["cuda_home"],
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="4",
        TORCHINDUCTOR_COMPILE_THREADS="1",
    )
    command = [
        config["python"],
        str(ROOT / "scripts/deploy.py"),
        "--ckpt-dir",
        str(checkpoint.parent),
        "--ckpt-name",
        checkpoint.name,
        "--port",
        str(config["port"]),
        "--compile-enabled",
        str(bool(config.get("rollout_compile_enabled", False))).lower(),
        "--inference-mode",
        str(config.get("rollout_inference_mode", "sync")),
        "--inference-horizon",
        str(config.get("rollout_inference_horizon", 32)),
        "--readiness-token",
        token,
    ]
    worker_dir = round_dir / "workers" / str(config["worker_id"])
    worker_dir.mkdir(parents=True, exist_ok=True)
    config_path = worker_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    prefix = "test" if evaluate else "collect"
    with (
        (worker_dir / f"{prefix}_server.log").open("w") as log,
        (worker_dir / f"{prefix}.log").open("w") as rollout_log,
    ):
        server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        client = WSPolicyClient(f"ws://127.0.0.1:{config['port']}", timeout=5, open_timeout=2)
        try:
            deadline = time.monotonic() + 600
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Policy server exited with {server.returncode}; see {log.name}")
                try:
                    pong = client.ping()
                    if pong.get("readiness_token") != token:
                        raise RuntimeError("Configured port belongs to another policy server")
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Policy server not ready; see {log.name}")
                    time.sleep(2)
            simulator_env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(config["gpu"]),
                MUJOCO_EGL_DEVICE_ID=str(config["gpu"]),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
                PYTHONFAULTHANDLER="1",
                MUJOCO_GL="egl",
                PYOPENGL_PLATFORM="egl",
                PYTHONPATH=f"{ROOT}:{config['libero_plus']}",
                LD_LIBRARY_PATH=config["egl_library_path"] + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
            )
            plan = json.loads((round_dir / "scenes.json").read_text())
            jobs_by_scene = defaultdict(list)
            for scene_index, trial in config["jobs"]:
                jobs_by_scene[int(scene_index)].append(int(trial))
            for scene_index, trials in jobs_by_scene.items():
                split = plan[scene_index]["split"]
                trials = [trial for trial in sorted(set(trials)) if trial in trial_ids(config, split)]
                if not trials:
                    continue
                batch_size = int(config.get("episodes_per_process", len(trials)))
                for start in range(0, len(trials), batch_size):
                    worker_config = dict(config, scene_indices=[scene_index], trial_indices=trials[start:start + batch_size])
                    config_path.write_text(yaml.safe_dump(worker_config, sort_keys=False))
                    for attempt in range(3):
                        try:
                            subprocess.run(
                                [
                                    config["simulator_python"],
                                    str(Path(__file__).resolve()),
                                    "--config",
                                    str(config_path),
                                    "--round",
                                    str(config["round"]),
                                    "--stage",
                                    "test" if evaluate else "collect",
                                    "--checkpoint",
                                    str(checkpoint),
                                ],
                                cwd=ROOT,
                                env=simulator_env,
                                stdout=rollout_log,
                                stderr=subprocess.STDOUT,
                                check=True,
                            )
                            break
                        except subprocess.CalledProcessError as error:
                            if error.returncode != -6 or attempt == 2:
                                raise
                            print(f"Worker {config['worker_id']}: simulator SIGABRT; retrying scene {scene_index}, trials {worker_config['trial_indices']}", flush=True)
                            time.sleep(2)
        finally:
            client.close()
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def assign_jobs(config, round_dir, scenes, workers, evaluate):
    """Balance only unfinished episodes so completed workers do not idle GPUs."""
    output = round_dir / ("test" if evaluate else "data")
    jobs = []
    for index, scene in enumerate(scenes):
        if not selected_scene(config, scene, evaluate):
            continue
        for trial in trial_ids(config, scene["split"]):
            record_path = (
                output / scene["suite"] / scene["name"] / f"episode_{trial:03d}" / "episode.json"
            )
            if not record_path.is_file():
                jobs.append((index, trial))
    costs = {
        job: config["max_steps"][scenes[job[0]]["suite"]]
        for job in jobs
    }
    assignments, loads = [[] for _ in range(workers)], [0] * workers
    for job in sorted(jobs, key=lambda item: -costs[item]):
        worker = min(range(workers), key=loads.__getitem__)
        assignments[worker].append(list(job))
        loads[worker] += costs[job]
    for assignment in assignments:
        suites = defaultdict(list)
        for job in assignment:
            suites[scenes[job[0]]["suite"]].append(job)
        assignment[:] = [job for row in zip_longest(*suites.values()) for job in row if job is not None]
    return assignments


def serve_and_collect(config, round_dir, checkpoint, evaluate):
    scenes = json.loads((round_dir / "scenes.json").read_text())
    gpus = [int(gpu) for gpu in str(config["rollout_gpus"]).split(",")]
    server_gpus = [int(gpu) for gpu in str(config.get("server_gpus", config["rollout_gpus"])).split(",")]
    workers = len(gpus) * config["workers_per_gpu"]
    assignments = assign_jobs(config, round_dir, scenes, workers, evaluate)
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    print(f"Launching {workers} rollout workers on GPUs {gpus}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        configs, restarted = {}, set()
        for worker, jobs in enumerate(assignments):
            if not jobs:
                continue
            worker_config = dict(
                config,
                worker_id=worker,
                gpu=gpus[worker % len(gpus)],
                server_gpu=server_gpus[worker % len(server_gpus)],
                port=config["port"] + worker,
                jobs=jobs,
                checkpoint_sha256=digest.hexdigest(),
            )
            future = pool.submit(serve_worker, worker_config, round_dir, checkpoint, evaluate)
            futures[future] = worker
            configs[worker] = worker_config
        failures = []
        pending = set(futures)
        output = round_dir / ("test" if evaluate else "data")
        total = sum(
            len(trial_ids(config, scene["split"]))
            for scene in scenes
            if selected_scene(config, scene, evaluate)
        )
        while pending:
            done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                error = future.exception()
                worker = futures[future]
                if error is None:
                    print(f"Worker {worker} finished", flush=True)
                elif isinstance(error, subprocess.CalledProcessError) and error.returncode == -6 and worker not in restarted:
                    restarted.add(worker)
                    retry_config = dict(configs[worker])
                    retry_config["jobs"] = [
                        [index, trial] for index, trial in retry_config["jobs"]
                        if not (output / scenes[index]["suite"] / scenes[index]["name"]
                                / f"episode_{trial:03d}" / "episode.json").is_file()
                    ]
                    print(f"Worker {worker}: restarting policy server after repeated simulator SIGABRT", flush=True)
                    retry = pool.submit(serve_worker, retry_config, round_dir, checkpoint, evaluate)
                    futures[retry] = worker
                    pending.add(retry)
                else:
                    failures.append(error)
                    print(f"Worker {worker} failed: {error}", flush=True)
            completed = sum(1 for _ in output.glob("*/*/episode_*/episode.json"))
            print(f"Episodes: {completed}/{total}; active workers: {len(pending)}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} rollout workers failed") from failures[0]
    finish_collection(config, round_dir, evaluate)
    print(f"Collection complete: {round_dir}", flush=True)


def run_round(config, round_dir):
    policy = config["policy_checkpoint"]
    teacher = config["teacher_checkpoint"]
    if config["round"] > 1:
        previous = json.loads((round_dir.parent / f"round_{config['round'] - 1:03d}" / "result.json").read_text())
        policy, teacher = previous["policy_checkpoint"], previous["teacher_checkpoint"]
    serve_and_collect(config, round_dir, policy, False)
    teacher_dir = round_dir / "teacher"
    command = [
        config["python"],
        str(ROOT / "scripts/consistency/train.py"),
        "--dataset-dir",
        str(round_dir / "data"),
        "--output-dir",
        str(teacher_dir),
        "--batch-size",
        str(config["teacher_batch_size"]),
        "--max-steps",
        str(config["teacher_steps"]),
        "--seed",
        str(config["seed"]),
    ]
    latest = teacher_dir / "checkpoint_latest.pt"
    command += ["--resume", str(latest)] if latest.exists() else ["--init-checkpoint", teacher]
    subprocess.run(
        command,
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(config["training_gpus"]), CUDA_HOME=config["cuda_home"]),
        check=True,
    )
    teacher_path = teacher_dir / "checkpoint_best.pt"
    if not teacher_path.exists():
        teacher_path = teacher_dir / "checkpoint_latest.pt"
    teacher = str(teacher_path)
    overrides = [
        "dataloader=libero",
        f"dataloader.dataset_dir={round_dir / 'data'}",
        f"training.finetune_ckpt_path={policy}",
        f"training.output_path={round_dir / 'policy'}",
        "training.num_epochs=null",
        f"training.max_steps={config['policy_steps']}",
        f"training.batch_size={config['policy_batch_size']}",
        f"training.validation_steps={config['policy_steps']}",
        "training.validation_generation_samples=0",
        f"training.validation_loss_batch_size={config['policy_batch_size']}",
        f"+consistency.checkpoint={teacher}",
    ]
    overrides += [f"+consistency.{key}={value}" for key, value in config["consistency"].items()]
    overrides += config["policy_overrides"]
    checkpoints = sorted((round_dir / "policy").glob("*/checkpoint_latest.safetensors"))
    if checkpoints:
        overrides = [v for v in overrides if not v.startswith("training.finetune_ckpt_path=")]
        overrides += [f"training.resume_ckpt_path={checkpoints[-1].parent}"]
    nproc = len(str(config["training_gpus"]).split(","))
    subprocess.run(
        [
            config["python"],
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc}",
            str(ROOT / "scripts/train.py"),
            *overrides,
        ],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(config["training_gpus"]), CUDA_HOME=config["cuda_home"]),
        check=True,
    )
    policy = str(sorted((round_dir / "policy").glob("*/checkpoint_latest.safetensors"))[-1])
    serve_and_collect(config, round_dir, policy, True)
    result = json.loads((round_dir / "test/results.json").read_text())
    save_json(
        round_dir / "result.json",
        {
            "policy_checkpoint": policy,
            "teacher_checkpoint": teacher,
            "success_rate": result["success_rate"],
            "test_episodes": result["total"],
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/consistency/ood.yaml"))
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--stage", choices=("plan", "rollout", "collect", "test", "run"), default="plan")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    config["round"] = args.round
    round_dir = Path(config["output_dir"]).resolve() / f"round_{args.round:03d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("plan", "rollout", "run"):
        scenes = select_scenes(config, args.round)
        plan_path = round_dir / "scenes.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != scenes:
            raise ValueError("Existing scene plan differs; use a new output directory")
        save_json(plan_path, scenes)
        (round_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        print(json.dumps({"round": args.round, "scenes": len(scenes), "output": str(round_dir)}))
    if args.stage == "run":
        run_round(config, round_dir)
    elif args.stage == "rollout":
        checkpoint = args.checkpoint or config["policy_checkpoint"]
        if args.round > 1 and not args.checkpoint:
            previous = json.loads((round_dir.parent / f"round_{args.round - 1:03d}" / "result.json").read_text())
            checkpoint = previous["policy_checkpoint"]
        serve_and_collect(config, round_dir, checkpoint, False)
    elif args.stage == "collect":
        collect(config, round_dir, args.checkpoint or config["policy_checkpoint"], evaluate=False)
    elif args.stage == "test":
        if "worker_id" in config and "scene_indices" in config:
            collect(config, round_dir, args.checkpoint or config["policy_checkpoint"], evaluate=True)
        else:
            serve_and_collect(config, round_dir, args.checkpoint or config["policy_checkpoint"], evaluate=True)


if __name__ == "__main__":
    main()
