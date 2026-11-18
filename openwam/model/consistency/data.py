from __future__ import annotations

from copy import copy
import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader, Dataset, DistributedSampler, Sampler, Subset

from openwam.dataloader.registry import build_dataset
from openwam.dataloader.utils.libero_conversion import stratified_episode_splits


@dataclass(frozen=True)
class LiberoConsistencyConfig:
    dataset_dir: str
    num_frames: int = 33
    video_stride: int = 4
    window_stride: int = 1
    height: int = 384
    width: int = 320
    multiview: bool = True
    target_camera: str = "observation.images.image"


@dataclass(frozen=True)
class RoboTwinConsistencyConfig:
    dataset_dir: str
    embodiment: str = "aloha-agilex"
    variant: str = "clean_50"
    action_mode: str = "eef"
    normalization_stats_path: str | None = None
    num_frames: int = 33
    video_stride: int = 4
    window_stride: int = 1
    height: int = 384
    width: int = 320
    multiview: bool = True
    camera_layout: tuple[str, str, str] = ("head_camera", "left_camera", "right_camera")
    target_camera: str = "head_camera"
    normalize_mode: str = "min-max"
    color_jitter: bool = False


def build_libero_dataset(config: LiberoConsistencyConfig, split: str = "train"):
    if (Path(config.dataset_dir) / "manifest.json").is_file():
        return RolloutDataset(config.dataset_dir, split, window_stride=config.window_stride)
    cfg = OmegaConf.create(
        {
            "type": "libero",
            "dataset_dir": config.dataset_dir,
            "action_mode": "eef",
            "unify_action": False,
            "num_frames": config.num_frames,
            "video_stride": config.video_stride,
            "window_stride": config.window_stride,
            "height": config.height,
            "width": config.width,
            "multiview": config.multiview,
            "target_camera": config.target_camera,
            "normalize_mode": "min-max",
            "color_jitter": {"enabled": False},
        }
    )
    return build_dataset(cfg, split=split)


def build_robotwin_dataset(config: RoboTwinConsistencyConfig, split: str = "train"):
    cfg = asdict(config)
    cfg.update(type="robotwin", unify_action=False, color_jitter={"enabled": config.color_jitter})
    return build_dataset(OmegaConf.create(cfg), split=split)


def split_episodes(dataset: Dataset, val_ratio: float = 0.05, test_ratio: float = 0.05, seed: int = 42):
    if isinstance(dataset, RolloutDataset):
        datasets = {
            name: RolloutDataset(dataset.root, name, window_stride=dataset.window_stride)
            for name in ("train", "val", "test")
        }
        return datasets, [
            {
                "dataset_dir": str(dataset.root.resolve()),
                "episodes": {name: [e["path"] for e in part.episodes] for name, part in datasets.items()},
                "scenes": dataset.manifest["scenes"],
            }
        ]
    from openwam.dataloader.robotwin import MultiTaskRoboTwinDataset

    if isinstance(dataset, MultiTaskRoboTwinDataset):
        subsets = {name: [] for name in ("train", "val", "test")}
        manifest = []
        for bucket in dataset._sub_datasets:
            records = [{"episode_index": index, "tasks": [bucket.task_name]}
                       for index in range(len(bucket._episode_files))]
            ids = stratified_episode_splits(records, seed=seed, val_fraction=val_ratio, test_fraction=test_ratio)
            for name, episode_ids in ids.items():
                selected = set(episode_ids)
                part = copy(bucket)
                part.split = "train" if name == "train" else "val"
                part._window_index = [
                    (ep, start) for ep, start in bucket._window_index
                    if ep in selected and start + bucket.video_stride < bucket._episode_lengths[ep]
                ]
                subsets[name].append(part)
            manifest.append({
                "dataset_dir": str(Path(bucket.data_root).resolve()),
                "episodes": {name: [Path(bucket._episode_files[i]).name for i in indices]
                             for name, indices in ids.items()},
                "task": bucket.task_name,
            })
        datasets = {name: ConcatDataset(parts) for name, parts in subsets.items()}
        for part in datasets.values():
            part.normalization_stats_path = dataset.normalization_stats_path
        return datasets, manifest

    buckets = dataset.buckets if hasattr(dataset, "buckets") else [dataset]
    subsets = {name: [] for name in ("train", "val", "test")}
    manifest = []
    for bucket in buckets:
        info = json.loads((bucket._dataset_dir / "meta/info.json").read_text())
        declared = info.get("splits", {})
        records = []
        for row in bucket._eps_df.to_dict("records"):
            if "tasks" in row:
                tasks = list(row["tasks"])
            else:
                table = bucket._load_data_table(int(row["data/chunk_index"]), int(row["data/file_index"]))
                task_ids = (
                    table["task_index"].slice(int(row["_data_row_offset"]), int(row["length"])).unique().to_pylist()
                )
                tasks = [bucket._task_idx_to_text[index] for index in task_ids]
            records.append({"episode_index": int(row["episode_index"]), "tasks": tasks})
        ids = declared if declared.get("val") and declared.get("test") else stratified_episode_splits(
            records, seed=seed, val_fraction=val_ratio, test_fraction=test_ratio)
        manifest.append({"dataset_dir": str(bucket._dataset_dir.resolve()), "episodes": ids})
        for name in subsets:
            subset = copy(bucket)
            subset._split = name
            if ids is declared:
                subset._eps_df = subset._build_episode_index(info)
            else:
                subset._eps_df = bucket._eps_df[bucket._eps_df.episode_index.isin(ids[name])].copy().reset_index(drop=True)
            subset._split = "train" if name == "train" else "val"
            subset._rebuild_episode_arrays()
            if name == "train":
                # Keep partial windows only when at least one four-action transition is valid.
                length = subset._ep_valid_end - subset._ep_valid_start
                starts = np.maximum(0, (length - subset._video_stride - 1) // subset._window_stride + 1)
                subset._cum_n_starts = np.concatenate([[0], np.cumsum(starts)]).astype(np.int64)
                subset._n_total = int(subset._cum_n_starts[-1])
            subsets[name].append(subset)
    datasets = {
        name: type(dataset)(parts) if hasattr(dataset, "buckets") else parts[0] for name, parts in subsets.items()
    }
    return datasets, manifest


def build_loader(
    dataset: Dataset,
    batch_size: int,
    workers: int,
    shuffle: bool,
    preprocess,
    distributed: bool = False,
    seed: int = 42,
    sampler=None,
):
    if distributed and sampler is None:
        if shuffle:
            sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
        else:
            dataset = Subset(dataset, range(dist.get_rank(), len(dataset), dist.get_world_size()))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=partial(collate_windows, preprocess=preprocess),
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


class MixedEpochSampler(Sampler[int]):
    def __init__(
        self,
        base_size: int,
        ood_size: int,
        ood_ratio: float,
        batch_size: int,
        seed: int,
        world_size: int = 1,
        rank: int = 0,
    ):
        if base_size <= 0 or ood_size <= 0:
            raise ValueError("mixed training requires non-empty base and OOD datasets")
        if not 0.0 < ood_ratio < 1.0:
            raise ValueError("ood_ratio must be in (0, 1)")
        self.base_size = base_size
        self.ood_size = ood_size
        self.ood_ratio = ood_ratio
        self.batch_size = batch_size
        self.seed = seed
        self.world_size = world_size
        self.rank = rank
        self.epoch = 0
        base_samples = int(np.ceil(ood_size * (1.0 - ood_ratio) / ood_ratio))
        self.total_size = base_samples + ood_size
        group = world_size * batch_size
        self.padded_size = int(np.ceil(self.total_size / group) * group)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        ood = torch.randperm(self.ood_size, generator=generator) + self.base_size
        base = []
        while len(base) < self.total_size - self.ood_size:
            base.extend(torch.randperm(self.base_size, generator=generator).tolist())
        base = torch.tensor(base[: self.total_size - self.ood_size], dtype=torch.int64)
        indices = torch.cat((base, ood))
        order = torch.randperm(self.total_size, generator=generator)
        indices = indices[order]
        if self.padded_size > self.total_size:
            indices = torch.cat((indices, indices[: self.padded_size - self.total_size]))
        return iter(indices[self.rank :: self.world_size].tolist())

    def __len__(self) -> int:
        return self.padded_size // self.world_size


def build_mixed_loader(
    base_dataset: Dataset,
    ood_dataset: Dataset | None,
    ood_ratio: float,
    batch_size: int,
    workers: int,
    seed: int,
    preprocess,
    distributed: bool = False,
):
    if ood_dataset is None or ood_ratio <= 0.0:
        return build_loader(base_dataset, batch_size, workers, True, preprocess, distributed, seed)
    if not 0.0 < ood_ratio < 1.0:
        raise ValueError("ood_ratio must be in (0, 1)")
    dataset = ConcatDataset([base_dataset, ood_dataset])
    sampler = MixedEpochSampler(
        len(base_dataset),
        len(ood_dataset),
        ood_ratio,
        batch_size,
        seed,
        world_size=dist.get_world_size() if distributed else 1,
        rank=dist.get_rank() if distributed else 0,
    )
    return build_loader(dataset, batch_size, workers, True, preprocess, distributed, seed, sampler)


def collate_windows(samples: list[dict[str, Any]], preprocess) -> dict[str, torch.Tensor]:
    if any(len(sample["video"]) != 9 for sample in samples):
        raise ValueError("consistency training expects nine video frames")
    return {
        "images": preprocess([frame for sample in samples for frame in sample["video"]]),
        "actions": torch.stack([sample["action"] for sample in samples]).float(),
        "action_masks": torch.stack([sample["action_mask"] for sample in samples]),
        "video_masks": torch.stack([sample["video_mask"] for sample in samples]),
    }


def transition_batch(
    features: torch.Tensor,
    actions: torch.Tensor,
    action_masks: torch.Tensor,
    video_masks: torch.Tensor,
    action_horizon: int = 4,
) -> dict[str, torch.Tensor]:
    batch, frames, tokens, channels = features.shape
    transitions = frames - 1
    if actions.shape[1] != transitions * action_horizon:
        raise ValueError("action horizon does not match the sampled video transitions")
    current = features[:, :-1]
    future = features[:, 1:]
    chunks = actions.reshape(batch, transitions, action_horizon, actions.shape[-1])
    masks = action_masks.reshape(batch, transitions, action_horizon, actions.shape[-1]).all(dim=(2, 3))
    masks = masks & video_masks[:, :-1] & video_masks[:, 1:]
    return {
        "current": current[masks],
        "future": future[masks],
        "actions": chunks[masks],
        "mask": masks,
    }


class ReplayDataset(ConcatDataset):
    def __init__(self, rollout, replay, ratio, seed):
        count = int(len(rollout) * ratio)
        indices = torch.randperm(len(replay), generator=torch.Generator().manual_seed(seed))[:count]
        if count > len(replay):
            raise ValueError("Requested replay subset exceeds the original LIBERO dataset")
        super().__init__([rollout, Subset(replay, indices.tolist())])
        self.normalization_stats_path = rollout.normalization_stats_path

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["consistency_only"] = index < self.cumulative_sizes[0]
        return sample


class NoiseConsistencyDataset(Dataset):
    """Mix normal FM windows with pure-noise consistency windows."""

    def __init__(self, dataset: Dataset, consistency_ratio: float = 0.5):
        if not 0.0 < consistency_ratio < 1.0:
            raise ValueError("consistency_ratio must be between zero and one")
        self.dataset = dataset
        self.consistency_ratio = consistency_ratio

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = dict(self.dataset[index])
        if (index % 1000) >= int(self.consistency_ratio * 1000):
            sample["consistency_only"] = False
            return sample
        frames = sample["video"]
        sample["video"] = [frames[0]] * len(frames)
        sample["video_mask"] = torch.ones(len(frames), dtype=torch.bool)
        sample["action"] = torch.zeros_like(sample["action"])
        sample["consistency_only"] = True
        return sample

    def __getattr__(self, name):
        return getattr(self.dataset, name)


class RolloutDataset(Dataset):
    def __init__(self, dataset_dir, split="train", *, policy=False, action_dim=10, window_stride=1, success_only=False,
                 condition_only=False):
        import json
        from pathlib import Path

        from openwam.dataloader.utils.normalization import materialize_eef_stats

        self.root = Path(dataset_dir)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.episodes = [
            e
            for e in self.manifest["episodes"]
            if e["split"] == split and (not policy or split != "train" or e["policy_train"])
            and (not success_only or e["success"])
        ]
        self.normalization_stats_path = str(self.root / "normalization_stats.npy")
        raw = np.load(self.normalization_stats_path, allow_pickle=True).item()
        self.stats = {
            k: materialize_eef_stats(raw[k], "min-max", dim=10, strict_minmax=False, force_rot6d_identity=True)
            for k in ("eef", "eef_state")
        }
        self.action_dim = action_dim
        self.condition_only = condition_only
        self.window_stride = window_stride
        self.counts = [
            max(0, (e["steps"] - (4 if split == "train" else 32)) // window_stride + 1) for e in self.episodes
        ]
        self.ends = np.cumsum(self.counts)

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def __getitem__(self, index):
        from PIL import Image

        from openwam.dataloader.utils.normalization import apply_normalization

        episode_index = int(np.searchsorted(self.ends, index, side="right"))
        episode = self.episodes[episode_index]
        start = (index - (int(self.ends[episode_index - 1]) if episode_index else 0)) * self.window_stride
        folder = self.root / episode["path"]
        video = np.load(folder / "video.npy", mmap_mode="r")
        states = np.load(folder / "states.npy", mmap_mode="r")
        indices = start + np.arange(9) * 4
        if self.condition_only:
            frames = [Image.fromarray(video[start])] * 9
            n = 32
        else:
            frames = [Image.fromarray(video[min(i, episode["steps"])]) for i in indices]
            n = min(32, episode["steps"] - start)
        state = apply_normalization(states[start], self.stats["eef_state"], "min-max")
        state[3:9] = states[start, 3:9]
        action = torch.zeros(32, self.action_dim)
        if not self.condition_only:
            actions = np.load(folder / "actions.npy", mmap_mode="r")
            native_actions = apply_normalization(actions[start : start + n], self.stats["eef"], "min-max")
            native_actions[:, 3:9] = actions[start : start + n, 3:9]
            action[:n, :10] = torch.from_numpy(native_actions.copy())
        mask = torch.zeros_like(action, dtype=torch.bool)
        mask[:n, :10] = True
        proprio = torch.zeros(self.action_dim)
        proprio[:10] = torch.from_numpy(state.copy())
        proprio_mask = torch.zeros(1, self.action_dim, dtype=torch.bool)
        proprio_mask[:, :10] = True
        sample = {
            "video": frames,
            "prompt": episode["instruction"],
            "action": action,
            "action_mask": mask,
            "video_mask": torch.ones(9, dtype=torch.bool) if self.condition_only else torch.from_numpy(indices <= episode["steps"]),
            "proprio": proprio,
            "proprio_mask": proprio_mask,
            "success": episode["success"],
            "scene": episode["scene"],
            "episode": episode["path"],
            "start": start,
        }
        if self.condition_only:
            sample["consistency_only"] = True
        return sample

    def unnormalize_action(self, action):
        value = np.asarray(action)[..., :10]
        stats = self.stats["eef"]
        result = (value + 1) * 0.5 * (stats["max"] - stats["min"]) + stats["min"]
        result[..., 3:9] = value[..., 3:9]
        return result
