"""Calibrate teacher error tolerances on successful training transitions."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import Subset

from openwam.dataloader.registry import build_dataset
from openwam.model.consistency.data import RolloutDataset, build_loader, split_episodes, transition_batch
from openwam.model.consistency.features import ImagePreprocessor
from openwam.model.consistency.loss import ConsistencyLoss


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--windows', type=int, default=8)
    parser.add_argument('--quantile', type=float, default=.9)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    cfg = OmegaConf.load(args.config)
    teacher = ConsistencyLoss(cfg.consistency, device)
    root = Path(cfg.dataloader.dataset_dir)
    if cfg.dataloader.type == 'robotwin':
        source = build_dataset(OmegaConf.merge(cfg.dataloader, {'unify_action': False}), split='train')
        parts, manifest = split_episodes(source, seed=int(cfg.project.seed))
        expected = json.loads(Path(cfg.dataloader.episode_split_manifest).read_text())['base']
        if manifest != expected:
            raise ValueError('Calibration episode split differs from the teacher split manifest')
        data = parts['train']
        begins, lengths, episode_ids = [], [], []
        base = 0
        for bucket in data.datasets:
            for index, (episode, start) in enumerate(bucket._window_index):
                if start == 0:
                    begins.append(base + index)
                    lengths.append(bucket._episode_lengths[episode])
                    episode_ids.append(bucket._episode_files[episode])
            base += len(bucket)
    elif (root / 'meta/info.json').is_file():
        data = build_dataset(OmegaConf.merge(cfg.dataloader, {'unify_action': False}), split='train')
        episodes = data._eps_df.to_dict('records')
        begins = data._cum_n_starts[:-1]
        lengths = data._ep_valid_end - data._ep_valid_start
        episode_ids = [e['episode_index'] for e in episodes]
    else:
        data = RolloutDataset(root, 'train', success_only=True)
        begins, lengths = data.ends - data.counts, [e['steps'] for e in data.episodes]
        episode_ids = [e['path'] for e in data.episodes]
    indices, windows = [], []
    for episode, begin, length in zip(episode_ids, begins, lengths):
        if length < 33:
            continue
        offsets = np.unique(np.linspace(0, length - 33, args.windows, dtype=np.int64))
        indices.extend(int(begin + offset) for offset in offsets)
        windows.extend({'episode': episode, 'start': int(offset)} for offset in offsets)
    loader = build_loader(Subset(data, indices[rank::world]), args.batch_size, args.workers,
                          False, ImagePreprocessor(None))
    errors = {'idm': [], 'fdm': []}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for index, batch in enumerate(loader):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            pixels = batch['images'].float() / 255
            z = teacher.encoder.encode_pixels(pixels).reshape(len(batch['actions']), 9, teacher.encoder.num_tokens, -1)
            transitions = transition_batch(z, batch['actions'], batch['action_masks'], batch['video_masks'])
            current, future, actions = (transitions[key] for key in ('current', 'future', 'actions'))
            idm = teacher.idm(current, future).actions
            fdm = teacher.fdm(current, actions).predicted_features
            errors['idm'].extend((idm.float() - actions.float()).square().flatten(1).mean(1).cpu().tolist())
            errors['fdm'].extend((fdm.float() - future.float()).square().flatten(1).mean(1).cpu().tolist())
            if rank == 0 and (index + 1) % 100 == 0:
                print(f'Calibrated {index + 1}/{len(loader)} batches per GPU', flush=True)
    if world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(errors, gathered, dst=0)
        if rank == 0:
            errors = {name: [value for part in gathered for value in part[name]] for name in errors}
    if rank == 0:
        metrics = {
            name: {'threshold': float(np.quantile(values, args.quantile)), 'mean': float(np.mean(values)),
                   'median': float(np.median(values)), 'transitions': len(values)}
            for name, values in errors.items()
        }
        report = dict(checkpoint=str(Path(cfg.consistency.checkpoint).resolve()), dataset=str(root.resolve()),
                      split='train', success_only=True, quantile=args.quantile, metrics=metrics, windows=windows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        np.savez(args.output.with_suffix('.npz'), **errors)
        print(json.dumps(metrics, indent=2), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
