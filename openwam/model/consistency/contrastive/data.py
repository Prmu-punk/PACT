"""Cached native-latent windows and reproducible task-balanced transition batches."""
import bisect
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def latent_transitions(video, actions, action_masks, video_masks):
    """[B,C,3,H,W] + 32 returned actions -> two 16-action transitions.

    The dataloader already shifts actions by one raw timestamp. Never shift again.
    A later causal latent depends on the entire observed prefix, not just its endpoint.
    """
    if video.ndim != 5 or video.shape[2] != 3 or actions.shape[1] != 32 or video_masks.shape[1] != 9:
        raise ValueError("Expected three latent timestamps, 32 actions, and nine RGB validity flags")
    if actions.shape[-1] == 80:
        indices = list(range(10)) + list(range(34, 44))
        actions, action_masks = actions[..., indices], action_masks[..., indices]
    if actions.shape[-1] != 20:
        raise ValueError("Clean50 contrastive supervision requires the 20D EEF action contract")
    valid = torch.stack([
        action_masks[:, :16].flatten(1).all(1) & video_masks[:, :5].all(1),
        action_masks[:, 16:32].flatten(1).all(1) & video_masks[:, :9].all(1),
    ], dim=1)
    return {
        "current": video[:, :, :2].transpose(1, 2),
        "future": video[:, :, 1:].transpose(1, 2),
        "actions": actions.reshape(len(actions), 2, 16, 20),
        "valid": valid,
    }


class PixelWindows(Dataset):
    def __init__(self, dataset, indices, episode_ids, task):
        self.dataset, self.indices = dataset, indices
        self.episode_ids, self.task = episode_ids, task

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        from openwam.model.video_backbone.wan.preprocess import preprocess_video

        sample = self.dataset[self.indices[index]]
        pixels = preprocess_video(sample["video"], dtype=torch.bfloat16, device="cpu").squeeze(0)
        return {
            "pixels": pixels, "actions": sample["action"], "action_masks": sample["action_mask"],
            "video_masks": sample["video_mask"],
            "meta": torch.tensor([self.episode_ids[sample["episode_index"]], sample["start_frame"], self.task]),
        }


def prepare_cache(config, device, rank=0, world=1, max_windows_per_task=0, task_limit=0):
    from torch.utils.data import DataLoader, Subset

    from openwam.model.consistency.data import RoboTwinConsistencyConfig, build_robotwin_dataset
    from openwam.model.video_backbone.encoder.wan22_vae import WanVideoVAEEncoder, _find_vae_file

    root = Path(config["cache_dir"])
    root.mkdir(parents=True, exist_ok=True)
    source = config["data"]
    split_path = source["split_manifest"]
    split_document = json.loads(Path(split_path).read_text())
    splits = {str(Path(item["dataset_dir"]).resolve()): item for item in split_document["base"]}
    for item in splits.values():
        parts = [set(item["episodes"][s]) for s in ("train", "val", "test")]
        if any(parts[i] & parts[j] for i in range(3) for j in range(i)):
            raise ValueError("Episode leakage in split manifest")
    stats_path = source["normalization_stats_path"]
    if not Path(stats_path).is_file():
        raise FileNotFoundError(stats_path)
    vae_path = _find_vae_file(config["vae_path"])
    identity = {
        "format": 1, "data": source, "split_sha256": file_digest(split_path),
        "normalization_sha256": file_digest(stats_path), "vae_sha256": file_digest(vae_path),
        "latent_shape": [48, 3, 24, 20], "storage_dtype": "float16",
        "pixel_preprocess": "wan_bfloat16_before_rescale",
        "max_windows_per_task": max_windows_per_task, "task_limit": task_limit,
    }
    identity_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (root / "manifest.json").exists():
        previous = json.loads((root / "manifest.json").read_text())
        if previous["identity_key"] != identity_key:
            raise ValueError("Cache inputs changed; use a different cache_dir")
        return previous

    dataset = build_robotwin_dataset(RoboTwinConsistencyConfig(
        dataset_dir=source["dataset_dir"], variant=str(source.get("variant", "clean_50")),
        normalization_stats_path=stats_path,
        window_stride=int(source.get("window_stride", 1)),
    ))
    if len(dataset._sub_datasets) != int(source.get("expected_tasks", 50)):
        raise ValueError("Unexpected Clean50 task count")
    encoder = WanVideoVAEEncoder.from_pretrained(config["vae_path"]).to(device).requires_grad_(False).eval()
    if rank == 0:
        atomic_json(root / "prepare_run.json", {"config": config, "world_size": world,
                    "identity_key": identity_key, "started_unix": time.time()})
    part_manifests = []
    episode_offset = 0
    for task, bucket in enumerate(dataset._sub_datasets):
        episode_ids = list(range(episode_offset, episode_offset + len(bucket._episode_files)))
        episode_offset += len(bucket._episode_files)
        if task_limit and task >= task_limit:
            break
        declared = splits[str(Path(bucket.data_root).resolve())]
        available = {Path(p).name for p in bucket._episode_files}
        if available != set().union(*(set(v) for v in declared["episodes"].values())):
            raise ValueError(f"Episode files differ from split manifest for {bucket.task_name}")
        for split in ("train", "val", "test"):
            names = set(declared["episodes"][split])
            indices = [i for i, (ep, start) in enumerate(bucket._window_index)
                       if Path(bucket._episode_files[ep]).name in names
                       and start + (17 if split == "train" else 33) <= bucket._episode_lengths[ep]]
            if max_windows_per_task and len(indices) > max_windows_per_task:
                indices = [indices[i] for i in np.linspace(0, len(indices) - 1, max_windows_per_task, dtype=int)]
            windows = PixelWindows(bucket, indices, episode_ids, task)
            shard_size = int(config["cache"]["shard_size"])
            for shard, start in enumerate(range(0, len(windows), shard_size)):
                relative = f"{split}/task_{task:03d}_{shard:05d}"
                part = root / relative
                info = {"path": relative, "count": min(shard_size, len(windows) - start),
                        "task": task, "task_name": bucket.task_name, "split": split, "identity_key": identity_key}
                part_manifests.append(info)
                if (len(part_manifests) - 1) % world != rank:
                    continue
                marker = part / "complete.json"
                if marker.exists():
                    if json.loads(marker.read_text()) != info:
                        raise ValueError(f"Stale cache shard: {part}")
                    continue
                part.mkdir(parents=True, exist_ok=True)
                shard_started = time.monotonic()
                n = info["count"]
                arrays = {
                    "latents": np.lib.format.open_memmap(part / "latents.npy", mode="w+", dtype="float16", shape=(n, 48, 3, 24, 20)),
                    "actions": np.lib.format.open_memmap(part / "actions.npy", mode="w+", dtype="float32", shape=(n, 32, 20)),
                    "valid": np.lib.format.open_memmap(part / "valid.npy", mode="w+", dtype="bool", shape=(n, 2)),
                    "meta": np.lib.format.open_memmap(part / "meta.npy", mode="w+", dtype="int64", shape=(n, 3)),
                }
                loader = DataLoader(Subset(windows, range(start, start + n)),
                                    batch_size=int(config["cache"]["batch_size"]),
                                    num_workers=int(config["cache"]["workers"]), pin_memory=True)
                offset = 0
                for batch in loader:
                    pixels = batch["pixels"].to(device, dtype=torch.bfloat16, non_blocking=True)
                    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        latent = encoder.batch_encode(pixels)
                    transitions = latent_transitions(latent, batch["actions"], batch["action_masks"], batch["video_masks"])
                    if not transitions["valid"].any(1).all() or not torch.isfinite(latent).all():
                        raise ValueError("Invalid cached window")
                    end = offset + len(pixels)
                    arrays["latents"][offset:end] = latent.cpu().float().numpy()
                    for name in ("actions", "meta"):
                        arrays[name][offset:end] = batch[name].numpy()
                    arrays["valid"][offset:end] = transitions["valid"].numpy()
                    offset = end
                for value in arrays.values():
                    value.flush()
                del arrays
                atomic_json(marker, info)
                elapsed = time.monotonic() - shard_started
                print(f"cache rank={rank} {relative}: {n} windows in {elapsed:.1f}s "
                      f"({n / elapsed:.2f} windows/s)", flush=True)
    if world > 1:
        torch.distributed.barrier()
    result = {"identity": identity, "identity_key": identity_key, "shards": part_manifests,
              "diagnostic": bool(max_windows_per_task or task_limit)}
    if rank == 0:
        if not all((root / item["path"] / "complete.json").exists() for item in part_manifests):
            raise RuntimeError("Cache is incomplete")
        atomic_json(root / "splits.json", split_document)
        atomic_json(root / "manifest.json", result)
    return result


class CachedTransitions(Dataset):
    def __init__(self, root, split):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.shards = [s for s in self.manifest["shards"] if s["split"] == split]
        self.ends = np.cumsum([s["count"] for s in self.shards]).tolist()
        self.task_indices = {}
        self.valid = []
        for start, shard in zip([0] + self.ends[:-1], self.shards):
            self.task_indices.setdefault(shard["task"], []).extend(range(start, start + shard["count"]))
            self.valid.append(np.load(self.root / shard["path"] / "valid.npy"))
        if not self.ends:
            raise ValueError(f"No {split} windows in cache")
        self.valid = np.concatenate(self.valid)
        self._arrays = {}

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        index, role = index if isinstance(index, tuple) else (index, 0)
        shard_index = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[shard_index - 1] if shard_index else 0)
        if shard_index not in self._arrays:
            path = self.root / self.shards[shard_index]["path"]
            self._arrays[shard_index] = {k: np.load(path / f"{k}.npy", mmap_mode="r")
                                         for k in ("latents", "actions", "meta")}
            if len(self._arrays) > 16:
                del self._arrays[next(iter(self._arrays))]
        arrays = self._arrays[shard_index]
        if not self.valid[index, role]:
            raise ValueError("Sampler selected a padded transition")
        return {
            "current": torch.from_numpy(arrays["latents"][offset, :, role].copy()),
            "future": torch.from_numpy(arrays["latents"][offset, :, role + 1].copy()),
            "actions": torch.from_numpy(arrays["actions"][offset, role * 16:(role + 1) * 16].copy()),
            "role": torch.tensor(role), "meta": torch.from_numpy(arrays["meta"][offset].copy()),
        }


class TaskBatchSampler(Sampler):
    """Global task-balanced batches; deterministic across workers and resumed steps."""
    def __init__(self, dataset, batch_size=256, tasks_per_batch=8, seed=42, rank=0, world=1,
                 steps=None, epoch=0, start_step=0):
        if batch_size % world or batch_size % tasks_per_batch:
            raise ValueError("Global batch must be divisible by ranks and tasks_per_batch")
        if tasks_per_batch > len(dataset.task_indices):
            raise ValueError("Not enough tasks for task-balanced sampling")
        self.dataset, self.batch_size, self.tasks_per_batch = dataset, batch_size, tasks_per_batch
        self.seed, self.rank, self.world = seed, rank, world
        self.steps = steps if steps is not None else math.ceil(len(dataset) / batch_size)
        self.epoch, self.start_step = epoch, start_step

    def __len__(self):
        return max(0, self.steps - self.start_step)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        task_ids = sorted(self.dataset.task_indices)
        pools, offsets = {}, {}
        per_task = self.batch_size // self.tasks_per_batch
        local = self.batch_size // self.world
        for step in range(self.steps):
            batch = []
            for task in rng.choice(task_ids, self.tasks_per_batch, replace=False):
                # One role per task keeps enough same-role candidates for conditional matching.
                role = int(rng.integers(2))
                available = np.asarray(self.dataset.task_indices[task])
                available = available[self.dataset.valid[available, role]]
                if not len(available):
                    role = 0
                    available = np.asarray(self.dataset.task_indices[task])
                key = (task, role)
                chosen = []
                while len(chosen) < per_task:
                    if key not in pools or offsets[key] == len(pools[key]):
                        pools[key] = rng.permutation(available)
                        offsets[key] = 0
                    n = min(per_task - len(chosen), len(pools[key]) - offsets[key])
                    chosen.extend(pools[key][offsets[key]:offsets[key] + n].tolist())
                    offsets[key] += n
                batch.extend((index, role) for index in chosen)
            rng.shuffle(batch)
            if step >= self.start_step:
                yield batch[self.rank * local:(self.rank + 1) * local]
