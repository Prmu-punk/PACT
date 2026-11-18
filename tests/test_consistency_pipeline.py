from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
from PIL import Image

from openwam.dataloader.libero import LiberoDataset, MultiLiberoDataset
from openwam.dataloader.utils.libero_conversion import stratified_episode_splits
from openwam.model.consistency.data import MixedEpochSampler, build_loader, collate_windows, split_episodes, transition_batch
from openwam.model.consistency.features import ImagePreprocessor, PatchFeatureEncoder


@pytest.mark.parametrize("code", [-6, 1])
def test_worker_restart(tmp_path, monkeypatch, code):
    import json
    import subprocess
    from scripts.consistency import pipeline

    scene = dict(suite="libero_goal", name="scene", split="train")
    (tmp_path / "scenes.json").write_text(json.dumps([scene]))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixed checkpoint")
    config = dict(rollout_gpus="0", workers_per_gpu=1, port=12345,
                  evaluation_splits=["train"], episodes={"train": 2},
                  max_steps={"libero_goal": 300})
    calls, finished = [], []

    def worker(cfg, folder, checkpoint, evaluate):
        calls.append(cfg["jobs"])
        trial = cfg["jobs"][0][1]
        path = folder / "test/libero_goal/scene" / f"episode_{trial:03d}/episode.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(checkpoint_sha256=cfg["checkpoint_sha256"], success=False)))
        if len(calls) == 1:
            raise subprocess.CalledProcessError(code, ["simulator"])

    monkeypatch.setattr(pipeline, "serve_worker", worker)
    monkeypatch.setattr(pipeline, "finish_collection", lambda *args: finished.append(True))
    if code == -6:
        pipeline.serve_and_collect(config, tmp_path, checkpoint, True)
        assert calls == [[[0, 0], [0, 1]], [[0, 1]]]
        assert finished == [True]
    else:
        with pytest.raises(RuntimeError, match="1 rollout workers failed"):
            pipeline.serve_and_collect(config, tmp_path, checkpoint, True)
        assert len(calls) == 1 and not finished


def test_patch_features_and_transition_contract():
    encoder = PatchFeatureEncoder(feature_dim=48, num_tokens=16, image_size=16)
    images = [Image.new("RGB", (32, 24), color=(i, 10, 20)) for i in range(9)]
    features = encoder(images).reshape(1, 9, 16, 48)
    actions = torch.randn(1, 32, 10)
    action_masks = torch.ones(1, 32, 10, dtype=torch.bool)
    video_masks = torch.ones(1, 9, dtype=torch.bool)
    result = transition_batch(features, actions, action_masks, video_masks)
    assert result["current"].shape == (8, 16, 48)
    assert result["future"].shape == (8, 16, 48)
    assert result["actions"].shape == (8, 4, 10)


def test_transition_masks_partial_window():
    features = torch.randn(1, 9, 16, 48)
    actions = torch.randn(1, 32, 10)
    action_masks = torch.ones(1, 32, 10, dtype=torch.bool)
    video_masks = torch.ones(1, 9, dtype=torch.bool)
    action_masks[:, 28:] = False
    result = transition_batch(features, actions, action_masks, video_masks)
    assert result["current"].shape[0] == 7


def make_bucket(name):
    bucket = LiberoDataset.__new__(LiberoDataset)
    bucket._dataset_dir = Path(name)
    (bucket._dataset_dir / "meta").mkdir(parents=True)
    (bucket._dataset_dir / "meta/info.json").write_text('{"splits": {"train": "0:40"}}')
    bucket._eps_df = pd.DataFrame(
        [
            {"episode_index": index, "tasks": [f"task_{index // 20}"], "length": 40, "_data_row_offset": index * 40}
            for index in range(40)
        ]
    )
    bucket._split = "train"
    bucket._num_frames = 33
    bucket._video_stride = 4
    bucket._window_stride = 1
    bucket._head_camera = bucket._left_wrist_camera = bucket._right_wrist_camera = None
    bucket._head_camera_choices = None
    bucket._rebuild_episode_arrays()
    return bucket


@pytest.mark.parametrize("multi", [False, True])
def test_episode_splits_are_stratified_disjoint_and_preserve_offsets(multi, tmp_path):
    buckets = [make_bucket(tmp_path / "first"), make_bucket(tmp_path / "second")] if multi else [make_bucket(tmp_path / "first")]
    source = MultiLiberoDataset(buckets) if multi else buckets[0]
    splits, manifest = split_episodes(source)
    assert manifest == split_episodes(source)[1]
    assert manifest != split_episodes(source, seed=43)[1]
    for index, original in enumerate(buckets):
        ids = manifest[index]["episodes"]
        assert ids == stratified_episode_splits(original._eps_df.to_dict("records"))
        assert not set(ids["train"]) & set(ids["val"])
        assert not set(ids["train"]) & set(ids["test"])
        assert not set(ids["val"]) & set(ids["test"])
        assert set().union(*map(set, ids.values())) == set(range(40))
        for name, dataset in splits.items():
            part = dataset.buckets[index] if multi else dataset
            assert part._eps_df.episode_index.tolist() == ids[name]
            assert part._eps_df.groupby(part._eps_df.episode_index // 20).size().tolist() == (
                [18, 18] if name == "train" else [1, 1]
            )
            np.testing.assert_array_equal(part._ep_data_row_offset, np.array(ids[name]) * 40)
            assert len(part) == len(ids[name]) * (36 if name == "train" else 8)
        assert len(original) == 1600


def test_worker_preprocessing_preserves_native_dino_pixels():
    rng = np.random.default_rng(42)
    images = [Image.fromarray(rng.integers(0, 256, (48, 40, 3), dtype=np.uint8)) for _ in range(9)]
    preprocess = ImagePreprocessor(32)
    expected = torch.stack(
        [
            torch.from_numpy(np.asarray(image.convert("RGB").resize((32, 32)), dtype="float32"))
            .permute(2, 0, 1)
            .div_(255.0)
            for image in images
        ]
    )
    pixels = preprocess(images)
    assert pixels.dtype == torch.uint8
    torch.testing.assert_close(pixels.float().div(255.0), expected, rtol=0, atol=0)
    sample = {
        "video": images,
        "action": torch.zeros(32, 10),
        "action_mask": torch.ones(32, 10, dtype=torch.bool),
        "video_mask": torch.ones(9, dtype=torch.bool),
    }
    batch = collate_windows([sample], preprocess)
    assert batch["images"].shape == (9, 3, 32, 32)
    loader = build_loader([sample, sample], 1, 2, False, preprocess)
    torch.testing.assert_close(next(iter(loader))["images"], pixels)


def test_task_labels_can_be_read_from_alpha_data_shards(tmp_path):
    bucket = make_bucket(tmp_path / "alpha")
    expected = split_episodes(bucket)[1]
    bucket._eps_df = bucket._eps_df.drop(columns="tasks")
    bucket._eps_df["data/chunk_index"] = 0
    bucket._eps_df["data/file_index"] = 0
    bucket._task_idx_to_text = {0: "task_0", 1: "task_1"}
    table = pa.table({"task_index": np.repeat([0, 1], 800)})
    bucket._load_data_table = lambda chunk, file: table
    assert split_episodes(bucket)[1] == expected


def test_patch_preprocessed_tensor_matches_image_input():
    encoder = PatchFeatureEncoder(feature_dim=48, num_tokens=16, image_size=16)
    images = [Image.new("RGB", (32, 24), color=(i, 10, 20)) for i in range(9)]
    torch.testing.assert_close(encoder(images), encoder(encoder.preprocess(images)), rtol=0, atol=0)


def test_distributed_validation_does_not_pad_or_repeat(monkeypatch):
    from openwam.model.consistency import data

    monkeypatch.setattr(data.dist, "get_world_size", lambda: 2)
    shards = []
    for rank in range(2):
        monkeypatch.setattr(data.dist, "get_rank", lambda: rank)
        loader = build_loader(list(range(7)), 2, 0, False, ImagePreprocessor(16), distributed=True)
        shards.append(set(loader.dataset.indices))
    assert not shards[0] & shards[1]
    assert shards[0] | shards[1] == set(range(7))


def test_mixed_epoch_sampler_covers_ood_without_replacement():
    sampler = MixedEpochSampler(10, 6, 0.5, batch_size=2, seed=42)
    indices = list(sampler)
    ood = [index for index in indices if index >= 10]
    assert len(indices) % 2 == 0
    assert len(ood) == 6
    assert set(ood) == set(range(10, 16))


def test_evaluate_weights_transitions_and_restores_training_mode(monkeypatch):
    from scripts.consistency import train

    encoder = PatchFeatureEncoder(feature_dim=48, num_tokens=16, image_size=16)
    model = torch.nn.Linear(1, 1).train()
    batches = [
        {
            "images": torch.zeros(size * 9, 3, 16, 16, dtype=torch.uint8),
            "actions": torch.full((size, 32, 10), value),
            "action_masks": torch.ones(size, 32, 10, dtype=torch.bool),
            "video_masks": torch.ones(size, 9, dtype=torch.bool),
        }
        for size, value in [(1, 2.0), (2, 6.0)]
    ]
    monkeypatch.setattr(train, "losses", lambda models, transitions: {"idm": transitions["actions"].mean()})
    metrics = train.evaluate({"idm": model}, encoder, batches, torch.device("cpu"))
    assert metrics["val/idm"] == pytest.approx(14 / 3)
    assert model.training


def test_checkpoint_contains_split_and_optimizer_state(tmp_path):
    from argparse import Namespace

    from scripts.consistency.train import save_checkpoint

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    splits = {"base": [{"episodes": {"train": [0], "val": [1], "test": [2]}}], "ood": []}
    for name in ("latest", "best"):
        save_checkpoint(
            tmp_path / f"checkpoint_{name}.pt", Namespace(), {"idm": model}, optimizer, 1, 0.5, 0.5, splits, 0, 1
        )
    checkpoint = torch.load(tmp_path / "checkpoint_latest.pt", weights_only=False)
    assert checkpoint["splits"] == splits
    assert checkpoint["optimizer"]["state"]
    assert checkpoint["batch_in_epoch"] == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkpoint_best.pt", "checkpoint_latest.pt"]


def test_rollout_windows_keep_outcomes_splits_and_terminal_frame(tmp_path):
    import json

    from openwam.model.consistency.data import RolloutDataset

    stats = {key: {"min": [-1.0] * 10, "max": [1.0] * 10} for key in ("eef", "eef_state")}
    np.save(tmp_path / "normalization_stats.npy", stats)
    records = []
    for i, (split, success, selected) in enumerate(
        (
            ("train", True, True),
            ("train", False, True),
            ("train", False, False),
            ("val", True, False),
            ("test", False, False),
        )
    ):
        folder = tmp_path / str(i)
        folder.mkdir()
        video = np.broadcast_to(np.arange(41, dtype=np.uint8)[:, None, None, None], (41, 4, 4, 3))
        np.save(folder / "video.npy", video)
        np.save(folder / "actions.npy", np.ones((40, 10), dtype=np.float32) * 0.2)
        np.save(folder / "states.npy", np.zeros((41, 10), dtype=np.float32))
        records.append(
            dict(
                path=str(i),
                split=split,
                success=success,
                policy_train=selected,
                steps=40,
                instruction="move",
                scene=f"scene{i}",
            )
        )
    (tmp_path / "manifest.json").write_text(json.dumps(dict(episodes=records, scenes=[])))
    teacher = RolloutDataset(tmp_path)
    policy = RolloutDataset(tmp_path, policy=True, action_dim=80)
    val = RolloutDataset(tmp_path, "val")
    assert len(teacher) == 3 * 37 and len(policy) == 2 * 37 and len(val) == 9
    assert policy[0]["success"] is True and policy[37]["success"] is False
    assert policy[36]["start"] == 36
    assert policy[36]["action_mask"].sum() == 40
    assert policy[36]["video_mask"].tolist() == [True, True] + [False] * 7
    assert np.asarray(policy[36]["video"][1])[0, 0, 0] == 40
    assert policy[0]["action"].shape == (32, 80)
    assert policy[0]["action_mask"][:, 10:].sum() == 0
    datasets, manifest = split_episodes(teacher)
    assert {e["path"] for e in datasets["val"].episodes} == {"3"}
    assert manifest[0]["episodes"]["test"] == ["4"]

    from openwam.model.consistency.data import ReplayDataset

    conditions = RolloutDataset(tmp_path, action_dim=80, condition_only=True)
    (tmp_path / "0" / "actions.npy").unlink()
    sample = conditions[36]
    assert sample["consistency_only"] is True
    assert sample["action"].count_nonzero() == 0
    assert sample["action_mask"][:, :10].all() and sample["video_mask"].all()
    assert all(frame is sample["video"][0] for frame in sample["video"])
    assert np.asarray(sample["video"][0])[0, 0, 0] == 36
    replay = ReplayDataset(conditions, conditions, 0.5, 42)
    assert len(replay.datasets[1]) == len(conditions) // 2
    assert len(set(replay.datasets[1].indices)) == len(replay.datasets[1])
    assert replay[0]["consistency_only"] is True
    assert replay[len(conditions)]["consistency_only"] is False


def test_scene_selection_preserves_holdouts_across_rounds(tmp_path):
    import json

    from scripts.consistency.pipeline import SUITES, select_scenes

    root = tmp_path / "libero/libero"
    classification = {}
    for suite in SUITES:
        folder = root / "init_files" / suite
        folder.mkdir(parents=True)
        classification[suite] = []
        for task in ("a", "ab"):
            (folder / f"{task}.pruned_init").touch()
            classification[suite] += [{"name": f"{task}_{i}"} for i in range(30)]
    (root / "benchmark").mkdir()
    (root / "benchmark/task_classification.json").write_text(json.dumps(classification))
    cfg = dict(libero_plus=str(tmp_path), seed=42, tasks_per_suite=1, scenes=dict(train=16, val=4, test=4))
    train, heldout = set(), set()
    for i in range(1, 12):
        plan = select_scenes(cfg, i)
        assert plan == select_scenes(cfg, i) and len(plan) == 96
        for scene in plan:
            key = (scene["suite"], scene["name"])
            (train if scene["split"] == "train" else heldout).add(key)
    assert not train & heldout


def test_fm_masks_failed_trajectories_and_all_failed_batch():
    from types import SimpleNamespace

    from openwam.model.architectures.base import BaseWAMArchitecture

    scheduler = SimpleNamespace(
        linear_timesteps_weights=torch.ones(1), training_weight=lambda ids: torch.ones(len(ids))
    )
    arch = SimpleNamespace(video_backbone=SimpleNamespace(scheduler=scheduler))
    prediction = torch.tensor([1.0, 100.0], requires_grad=True)
    inputs = {"fm_sample_mask": torch.tensor([True, False])}
    ids = torch.zeros(2, dtype=torch.long)
    video = BaseWAMArchitecture._compute_video_loss(
        arch, prediction.reshape(2, 1, 1, 1, 1), torch.zeros(2, 1, 1, 1, 1), ids, inputs, "cpu"
    )
    action = BaseWAMArchitecture._compute_action_loss(
        arch, prediction.reshape(2, 1, 1), torch.zeros(2, 1, 1), ids, scheduler, inputs, "cpu"
    )
    assert video.item() == action.item() == 1
    (video + action).backward()
    assert prediction.grad[0] != 0 and prediction.grad[1] == 0
    inputs["fm_sample_mask"][:] = False
    action = BaseWAMArchitecture._compute_action_loss(
        arch, prediction.reshape(2, 1, 1), torch.zeros(2, 1, 1), ids, scheduler, inputs, "cpu"
    )
    assert action.item() == 0 and action.requires_grad


@pytest.mark.parametrize('baseline', [False, True])
def test_joint_loss(baseline):
    from types import SimpleNamespace

    from openwam.model.action_backbone.scheduler import ActionScheduler
    from openwam.model.architectures.base import BaseWAMArchitecture

    class Joint(torch.nn.Module):
        compute_loss = BaseWAMArchitecture.compute_loss
        _compute_video_loss = BaseWAMArchitecture._compute_video_loss
        _compute_action_loss = BaseWAMArchitecture._compute_action_loss
        bridge_mode = "joint"
        dtype = torch.float32
        device = torch.device("cpu")

        def __init__(self):
            super().__init__()
            self.velocity = torch.nn.Parameter(torch.tensor(0.2))
            scheduler = ActionScheduler()
            scheduler.set_timesteps(1000, training=True)
            self.video_backbone = SimpleNamespace(scheduler=scheduler)
            self.action_backbone = SimpleNamespace(scheduler=scheduler)

        def forward(self, action, time, **inputs):
            self.observed = (action, time, inputs)
            return torch.ones_like(inputs["latents"]) * self.velocity, torch.ones_like(action) * self.velocity

    class Teacher:
        source = "noise"
        lambda_idm = lambda_fdm = 1

        def __call__(self, backbone, video, action, first, action_mask, video_mask):
            self.clean = video, action
            return action.square().mean(), video.square().mean()

    arch, teacher = Joint(), Teacher()
    original_video = torch.zeros(2, 1, 9, 1, 1)
    original_actions = torch.zeros(2, 32, 10)
    result = arch.compute_loss(
        actions=original_actions,
        input_latents=original_video,
        first_frame_latents=original_video[:, :, :1],
        action_is_pad=torch.zeros_like(original_actions, dtype=torch.bool),
        video_is_pad=torch.zeros(2, 8, dtype=torch.bool),
        success=torch.zeros(2, dtype=torch.bool) if baseline else torch.tensor([True, False]),
        consistency_only=None if baseline else torch.ones(2, dtype=torch.bool),
        consistency_video_mask=torch.ones(2, 9, dtype=torch.bool),
        consistency_first_images=torch.zeros(2, 3, 4, 4),
        consistency=None if baseline else teacher,
    )
    if baseline:
        assert result["loss_video"].item() == result["loss_action"].item() == 0
        result["loss"].backward()
        assert arch.velocity.grad.item() == 0
        return
    noisy_action, time, inputs = arch.observed
    torch.testing.assert_close(time, inputs["timestep"])
    assert (time == 1000).all()
    expected_video = inputs["latents"] - (time / 1000).view(2, 1, 1, 1, 1) * arch.velocity
    expected_video[:, :, 0] = 0
    torch.testing.assert_close(teacher.clean[0], expected_video)
    torch.testing.assert_close(teacher.clean[1], noisy_action - (time / 1000).view(2, 1, 1) * arch.velocity)
    assert result["loss_video"].item() == result["loss_action"].item() == 0
    result["loss"].backward()
    assert arch.velocity.grad.abs() > 0

    mask = torch.tensor([True, False])
    clean_video = torch.randn_like(original_video)
    clean_actions = torch.randn_like(original_actions)
    kwargs = dict(
        first_frame_latents=clean_video[:, :, :1].clone(),
        action_is_pad=torch.zeros_like(clean_actions, dtype=torch.bool),
        video_is_pad=torch.zeros(2, 8, dtype=torch.bool),
        consistency_only=mask,
        consistency_video_mask=torch.ones(2, 9, dtype=torch.bool),
        consistency_first_images=torch.zeros(2, 3, 4, 4),
    )
    torch.manual_seed(123)
    mixed = arch.compute_loss(actions=clean_actions, input_latents=clean_video, consistency=teacher, **kwargs)
    noisy_action, time, inputs = arch.observed
    assert time[0] == inputs["timestep"][0] == 1000
    assert time[1] != inputs["timestep"][1]
    assert len(teacher.clean[0]) == 1
    expected = inputs["latents"][:1] - arch.velocity
    expected[:, :, :1] = kwargs["first_frame_latents"][:1]
    torch.testing.assert_close(teacher.clean[0], expected)
    torch.testing.assert_close(teacher.clean[1], noisy_action[:1] - arch.velocity)
    first_grad = torch.autograd.grad(mixed["loss"], arch.velocity)[0]

    changed_video, changed_action = clean_video.clone(), clean_actions.clone()
    changed_video[0, :, 1:] += 100
    changed_action[0] += 100
    torch.manual_seed(123)
    changed = arch.compute_loss(actions=changed_action, input_latents=changed_video, consistency=teacher, **kwargs)
    for key in mixed:
        torch.testing.assert_close(changed[key], mixed[key])
    torch.testing.assert_close(torch.autograd.grad(changed["loss"], arch.velocity)[0], first_grad)

    torch.manual_seed(123)
    plain = arch.compute_loss(actions=clean_actions, input_latents=clean_video, **kwargs)
    for key in ["loss_video", "loss_action"]:
        torch.testing.assert_close(mixed[key], plain[key])

    teacher.clean = None
    kwargs["consistency_only"] = torch.zeros_like(mask)
    fm_only = arch.compute_loss(actions=clean_actions, input_latents=clean_video, consistency=teacher, **kwargs)
    assert teacher.clean is None
    assert fm_only["loss_idm"] == fm_only["loss_fdm"] == 0

    from unittest.mock import patch

    teacher.source = "interpolated"
    teacher.sigma_min, teacher.sigma_max = .1, .4
    kwargs.pop("consistency_only")
    kwargs["success"] = torch.ones(2, dtype=torch.bool)
    sigmas = arch.video_backbone.scheduler.sigmas
    ids = torch.stack([(sigmas - .2).abs().argmin(), (sigmas - .7).abs().argmin()])
    torch.manual_seed(42)
    with patch("torch.randint", side_effect=[ids, torch.zeros(2, dtype=torch.long), ids]):
        full = arch.compute_loss(actions=clean_actions, input_latents=clean_video, consistency=teacher, **kwargs)
    noisy_action, time, inputs = arch.observed
    torch.testing.assert_close(time, inputs["timestep"])
    assert len(teacher.clean[0]) == 1
    sigma = sigmas[ids[:1]]
    expected = inputs["latents"][:1] - sigma.view(1, 1, 1, 1, 1) * arch.velocity
    expected[:, :, :1] = kwargs["first_frame_latents"][:1]
    torch.testing.assert_close(teacher.clean[0], expected)
    torch.testing.assert_close(teacher.clean[1], noisy_action[:1] - sigma.view(1, 1, 1) * arch.velocity)
    assert full["loss_video"] > 0 and full["loss_action"] > 0
    teacher.lambda_idm = teacher.lambda_fdm = .25
    torch.manual_seed(42)
    with patch("torch.randint", side_effect=[ids, torch.zeros(2, dtype=torch.long), ids]):
        reduced = arch.compute_loss(actions=clean_actions, input_latents=clean_video, consistency=teacher, **kwargs)
    for key in ("loss_video", "loss_action", "loss_idm", "loss_fdm"):
        torch.testing.assert_close(reduced[key], full[key])
    torch.testing.assert_close(full["loss"] - reduced["loss"], .75 * (full["loss_idm"] + full["loss_fdm"]))
    reduced["loss"].backward()
    assert torch.isfinite(arch.velocity.grad) and arch.velocity.grad.abs() > 0


def test_rollout_seed():
    import importlib.util

    from openwam.deploy.policy import WAMPolicy

    path = Path(__file__).parents[1] / "benchmarks/libero-plus/openwam2libero_interface.py"
    spec = importlib.util.spec_from_file_location("plus_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Client:
        def __init__(self):
            self.requests = []

        def ping(self):
            return {"type": "pong", "representation": "eef"}

        def reset(self):
            return {"type": "reset_ack"}

        def predict_chunk(self, payload):
            self.requests.append(payload)
            return {"actions": [[0, 0, 0, 1, 0, 0, 0, 1, 0, 1]] * 2}

    client = Client()
    policy = module.OpenWAMLiberoPolicy(_client=client, send_state=False)
    obs = {
        "agentview_image": np.zeros((16, 16, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((16, 16, 3), dtype=np.uint8),
    }
    policy.reset(seed=123)
    for index, seed in enumerate((123, 125)):
        policy.act(obs, "move")
        payload = client.requests[-1]
        assert payload["seed"] == seed
        assert WAMPolicy._build_conditions(None, payload)["seed"] == seed
        policy.act(obs, "move")
        assert len(client.requests) == index + 1
    policy.act(obs, "move")
    policy.reset()
    policy.act(obs, "move")
    assert "seed" not in client.requests[-1]


@pytest.mark.parametrize('evaluate', [False, True])
def test_job_assignment(tmp_path, evaluate):
    from scripts.consistency.pipeline import assign_jobs

    scenes = [
        dict(suite=suite, split=split, name=f'{split}_{index}')
        for suite in ("short", "long")
        for split in ("train", "val", "test")
        for index in range(4)
    ]
    config = dict(episodes=dict(train=12, val=4, test=10), max_steps=dict(short=220, long=520))
    if evaluate:
        config['evaluation_splits'] = ['train', 'val']
        config['trial_indices'] = [12, 13, 14]
    expected = {
        (i, trial) for i, scene in enumerate(scenes) if scene['split'] != 'test'
        for trial in (config['trial_indices'] if evaluate else range(config['episodes'][scene['split']]))
    }
    finished = min(expected)
    scene = scenes[finished[0]]
    record = tmp_path / ('test' if evaluate else 'data') / scene['suite'] / scene['name'] / f'episode_{finished[1]:03d}' / 'episode.json'
    record.parent.mkdir(parents=True)
    record.write_text('{}')
    expected.remove(finished)
    assignments = assign_jobs(config, tmp_path, scenes, 8, evaluate)
    jobs = [tuple(job) for group in assignments for job in group]
    assert len(jobs) == len(set(jobs)) and set(jobs) == expected
    loads = [
        sum(config['max_steps'][scenes[i]['suite']] for i, trial in group)
        for group in assignments
    ]
    assert min(loads) > 0 and max(loads) - min(loads) <= 520
