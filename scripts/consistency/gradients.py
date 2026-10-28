"""Measure exact per-loss parameter gradients without optimizer updates."""

import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf

from openwam.deploy.model_loader import load_from_checkpoint_dir
from openwam.model.consistency.data import RolloutDataset
from openwam.model.consistency.loss import ConsistencyLoss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--suite', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261027)
    data = RolloutDataset(ROOT / 'outputs/consistency/ood/round_001/data', action_dim=80)
    candidates = [i for i, e in enumerate(data.episodes)
                  if e['success'] and e['suite'] == args.suite and e['steps'] >= 96]
    chosen = [candidates[0], next(i for i in candidates if data.episodes[i]['scene'] != data.episodes[candidates[0]]['scene'])]
    samples = []
    for i in chosen:
        start = (data.episodes[i]['steps'] - 32) // 2
        samples.append(data[int(data.ends[i] - data.counts[i]) + start])
    print('LOAD', args.checkpoint, args.suite, flush=True)
    cfg, model = load_from_checkpoint_dir(str(args.checkpoint.parent), ckpt_name=args.checkpoint.name, device='cuda:0')
    model.train()
    for name in cfg.model.freeze:
        model.freeze_modules([name], no_grad=name not in ('video_backbone.vae', 'video_backbone.video_encoder'))
    model.init_training_schedulers(1000)
    model.set_training_runtime(use_gradient_checkpointing=True)
    teacher_cfg = OmegaConf.load(ROOT / 'configs/consistency/ood.yaml').consistency
    teacher_cfg.checkpoint = str(ROOT / 'outputs/consistency/ood/round_001/teacher/checkpoint_latest.pt')
    teacher = ConsistencyLoss(teacher_cfg, torch.device('cuda:0'))
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [('video' if n.startswith('video_backbone.') else 'action' if n.startswith('action_backbone.') else 'proprio') for n, _ in params]
    names = ['video_fm', 'action_fm', 'idm', 'fdm']
    captured = {}
    for key, method in [('video_fm', '_compute_video_loss'), ('action_fm', '_compute_action_loss')]:
        original = getattr(model, method)
        def capture(*a, original=original, key=key, **kw):
            value = original(*a, **kw)
            captured[key] = value
            return value
        setattr(model, method, capture)
    def capture_teacher(module, inputs, output):
        captured['idm'], captured['fdm'] = output
    teacher.register_forward_hook(capture_teacher)
    inputs = model.prepare_inputs(samples)
    report = dict(checkpoint=str(args.checkpoint.resolve()), suite=args.suite,
                  samples=[dict(episode=s['episode'], start=s['start']) for s in samples],
                  batch_size=len(samples), parameter_count=sum(p.numel() for _, p in params),
                  loss_order=names, mode='train, no optimizer, bf16 gradients; float32 dot products', measurements=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for requested in [0.12, 0.25, 0.38]:
        started = time.monotonic()
        sigmas = model.video_backbone.scheduler.sigmas.cpu()
        timestep_id = int((sigmas - requested).abs().argmin())
        torch.manual_seed(20261027)
        def fixed_time(low, high, size, **kw):
            return torch.full(size, timestep_id, dtype=torch.long, **kw)
        with patch('torch.randint', fixed_time):
            fm_result = model.compute_loss(**dict(inputs))
            fm_losses = captured.copy()
            result = model.compute_loss(
                consistency=teacher,
                consistency_only=torch.ones(len(samples), dtype=torch.bool, device=model.device),
                **dict(inputs))
            captured.update(fm_losses)
        values = {k: float(captured[k].detach()) for k in names}
        print('FORWARD', float(sigmas[timestep_id]), values, flush=True)
        gradients = []
        for j, key in enumerate(names):
            grad = torch.autograd.grad(captured[key], [p for _, p in params],
                                       retain_graph=j < len(names) - 1, allow_unused=True)
            gradients.append([None if g is None else g.detach().cpu() for g in grad])
            del grad
            print('BACKWARD', key, flush=True)
        grams = {g: torch.zeros(4, 4, device='cuda', dtype=torch.float64) for g in ['all', 'video', 'action', 'proprio']}
        for i, (_, param) in enumerate(params):
            vector = torch.stack([torch.zeros(param.numel(), device='cuda') if row[i] is None
                                  else row[i].to(device='cuda', dtype=torch.float32).flatten() for row in gradients])
            matrix = (vector @ vector.T).double()
            grams[groups[i]] += matrix
            grams['all'] += matrix
            del vector, matrix
        measurements = {}
        for group, gram in grams.items():
            matrix = gram.cpu().numpy()
            norms = np.sqrt(np.diag(matrix))
            cosine = matrix / np.maximum(norms[:, None] * norms[None, :], 1e-30)
            measurements[group] = dict(norms=norms.tolist(), cosine=cosine.tolist(), gram=matrix.tolist())
        report['measurements'].append(dict(fm_sigma=float(sigmas[timestep_id]), consistency_sigma=1.0, losses=values,
                                           groups=measurements, seconds=time.monotonic()-started))
        args.output.write_text(json.dumps(report, indent=2))
        print('SAVED', args.output, report['measurements'][-1]['seconds'], flush=True)
        del gradients, result, fm_result, fm_losses, grams
        captured.clear()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
