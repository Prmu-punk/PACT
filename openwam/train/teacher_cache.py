import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CACHE_EPOCHS = 10
CACHE_SCHEMA = "wam_policy_clean_v1"


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return {**self.dataset[index], "cache_index": index}


def cache_seed(seed, cycle, index, slot, purpose="noise"):
    key = f"{seed}:{cycle}:{index}:{slot}:{purpose}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") & ((1 << 63) - 1)


def cache_slot(seed, cycle, index, epoch):
    generator = torch.Generator().manual_seed(cache_seed(seed, cycle, index, 0, "order"))
    return int(torch.randperm(CACHE_EPOCHS, generator=generator)[epoch % CACHE_EPOCHS])


def sample_draw(seed, cycle, index, slot, video_shape, action_shape, video_bounds, action_steps):
    generator = torch.Generator().manual_seed(cache_seed(seed, cycle, index, slot))
    video_id = int(torch.randint(*video_bounds, (1,), generator=generator))
    video_noise = torch.randn(video_shape, generator=generator, dtype=torch.bfloat16)
    action_id = int(torch.randint(action_steps, (1,), generator=generator))
    action_noise = torch.randn(action_shape, generator=generator, dtype=torch.bfloat16)
    return (video_id, action_id), video_noise, action_noise


def schedule_spec(architecture, training):
    video = architecture.video_backbone.scheduler
    action = architecture.action_backbone.scheduler
    return {
        "video_bounds": [int(training.min_timestep_boundary * len(video.timesteps)),
                         int(training.max_timestep_boundary * len(video.timesteps))],
        "action_steps": len(action.timesteps),
        "video_sigmas_sha256": hashlib.sha256(video.sigmas.cpu().numpy().tobytes()).hexdigest(),
        "action_sigmas_sha256": hashlib.sha256(action.sigmas.cpu().numpy().tobytes()).hexdigest(),
    }


def dataset_signature(data_cfg, size):
    from omegaconf import OmegaConf

    config = OmegaConf.to_container(data_cfg, resolve=True)
    config["split"] = "train"
    root = Path(config["dataset_dir"])
    digest = hashlib.sha256(json.dumps([config, size], sort_keys=True).encode())
    for path in sorted(root.rglob("meta/*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    for path in sorted(root.rglob("meta/episodes/**/*.parquet")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@torch.no_grad()
def teacher_clean_predictions(architecture, inputs, video_noise, action_noise, timestep_ids):
    clean_video, clean_action = inputs["input_latents"], inputs["actions"]
    device, dtype = clean_video.device, clean_video.dtype
    video_noise, action_noise = video_noise.to(clean_video), action_noise.to(clean_action)
    schedulers = (architecture.video_backbone.scheduler, architecture.action_backbone.scheduler)
    kwargs = dict(inputs)
    for key in ("actions", "input_latents", "latents", "action_is_pad", "video_is_pad",
                "max_timestep_boundary", "min_timestep_boundary", "use_gradient_checkpointing",
                "use_gradient_checkpointing_offload"):
        kwargs.pop(key, None)
    proprio_mask = kwargs.pop("proprio_mask", None)
    if proprio_mask is not None:
        kwargs["_proprio_sample_mask"] = proprio_mask
    kwargs.update(fuse_vae_embedding_in_latents=True, num_clean_prefix_frames=1)
    results = []
    for direction, scheduler in enumerate(schedulers):
        sigma = scheduler.sigmas[timestep_ids[:, direction]].to(device=device, dtype=dtype)
        video_sigma = sigma if direction == 0 else 1 - sigma
        action_sigma = 1 - sigma if direction == 0 else sigma
        vs, acs = video_sigma[:, None, None, None, None], action_sigma[:, None, None]
        noisy_video = (1 - vs) * clean_video + vs * video_noise
        noisy_video[:, :, :1] = inputs["first_frame_latents"]
        noisy_action = (1 - acs) * clean_action + acs * action_noise
        time = (1 - sigma) * architecture.video_backbone.scheduler.num_train_timesteps
        vp, ap = architecture(
            noisy_action, time, latents=noisy_video, timestep=time,
            bridge_direction=torch.full((len(sigma),), direction, device=device, dtype=torch.long),
            **kwargs,
        )
        if direction == 0:
            clean = noisy_video[:, :, 1:].float() + sigma[:, None, None, None, None].float() * vp[:, :, 1:].float()
        else:
            clean = noisy_action.float() + sigma[:, None, None].float() * ap.float()
        if not torch.isfinite(clean).all():
            raise RuntimeError(f"Non-finite teacher target in direction {direction}")
        results.append(clean.to(torch.bfloat16))
    return tuple(results)


class TeacherCache:
    def __init__(self, directory, *, cycle, signature, schedule):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "metadata.json").read_text())
        m = self.metadata
        if (m["schema"] != CACHE_SCHEMA or m["status"] != "ready" or m["cycle"] != cycle
                or m["dataset_signature"] != signature or m["schedule"] != schedule
                or m["torch_version"] != torch.__version__):
            raise ValueError("Teacher cache is incomplete or mismatched (data/cycle/scheduler/RNG version).")
        self.arrays = {}
        for name, spec in m["arrays"].items():
            path = self.directory / spec["file"]
            if path.stat().st_size != int(np.prod(spec["shape"])) * np.dtype(spec["dtype"]).itemsize:
                raise ValueError(f"Truncated teacher cache: {path}")
            self.arrays[name] = np.memmap(path, mode="r", dtype=spec["dtype"], shape=tuple(spec["shape"]))

    def batch(self, indices, epoch, device):
        m = self.metadata
        if epoch // CACHE_EPOCHS != m["cycle"]:
            raise ValueError("Cache exhausted; regenerate the next ten-epoch cycle before continuing.")
        slots = [cache_slot(m["seed"], m["cycle"], int(i), epoch) for i in indices]
        draws = [sample_draw(m["seed"], m["cycle"], int(i), s, m["video_noise_shape"],
                             m["action_noise_shape"], m["schedule"]["video_bounds"],
                             m["schedule"]["action_steps"]) for i, s in zip(indices, slots)]
        ids = torch.tensor([d[0] for d in draws], dtype=torch.long)
        if not np.array_equal(ids.numpy(), self.arrays["timesteps"][indices, slots]):
            raise ValueError("Cached timesteps do not match replayed RNG.")
        result = {"timestep_ids": ids,
                  "video_noise": torch.stack([d[1] for d in draws]).to(device),
                  "action_noise": torch.stack([d[2] for d in draws]).to(device)}
        for name in ("video", "action"):
            result[name] = torch.from_numpy(self.arrays[name][indices, slots].copy()).view(torch.bfloat16).to(device)
        return result
