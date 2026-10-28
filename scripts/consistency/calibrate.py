"""Calibrate teacher error tolerances on successful training transitions."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf

from openwam.model.consistency.data import RolloutDataset, transition_batch
from openwam.model.consistency.loss import ConsistencyLoss


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--windows', type=int, default=8)
    parser.add_argument('--quantile', type=float, default=.9)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = OmegaConf.load(args.config)
    teacher = ConsistencyLoss(cfg.consistency, 'cuda:0')
    data = RolloutDataset(cfg.dataloader.dataset_dir, 'train', success_only=True)
    errors = {'idm': [], 'fdm': []}
    windows = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for index, episode in enumerate(data.episodes):
            begin = int(data.ends[index] - data.counts[index])
            offsets = np.unique(np.linspace(0, episode['steps'] - 32, args.windows, dtype=np.int64))
            for offset in offsets:
                sample = data[begin + int(offset)]
                pixels = torch.from_numpy(np.stack([np.asarray(frame) for frame in sample['video']]))
                pixels = pixels.permute(0, 3, 1, 2).to('cuda', dtype=torch.float32) / 255
                z = teacher.encoder.encode_pixels(pixels).unsqueeze(0)
                transitions = transition_batch(
                    z, sample['action'][None].cuda(), sample['action_mask'][None].cuda(),
                    sample['video_mask'][None].cuda(),
                )
                current, future, actions = (transitions[key] for key in ('current', 'future', 'actions'))
                idm = teacher.idm(current, future).actions
                fdm = teacher.fdm(current, actions).predicted_features
                errors['idm'].extend((idm.float() - actions.float()).square().flatten(1).mean(1).cpu().tolist())
                errors['fdm'].extend((fdm.float() - future.float()).square().flatten(1).mean(1).cpu().tolist())
                windows.append({'episode': sample['episode'], 'start': sample['start']})
            print(f'Calibrated {index + 1}/{len(data.episodes)} episodes', flush=True)
    metrics = {
        name: {'threshold': float(np.quantile(values, args.quantile)), 'mean': float(np.mean(values)),
               'median': float(np.median(values)), 'transitions': len(values)}
        for name, values in errors.items()
    }
    report = dict(checkpoint=str(Path(cfg.consistency.checkpoint).resolve()), dataset=str(data.root.resolve()),
                  split='train', success_only=True, quantile=args.quantile, metrics=metrics, windows=windows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    np.savez(args.output.with_suffix('.npz'), **errors)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
