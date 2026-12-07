"""Measure FM/IDM/FDM parameter-gradient angles on clean50 training windows."""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.train import _disable_training_compilation

_disable_training_compilation()

from openwam.dataloader.registry import build_dataset
from openwam.deploy.model_loader import load_from_checkpoint_dir
from openwam.model.consistency.data import split_episodes


def select_samples(cfg, seed, max_tasks=None, num_samples=None):
    random.seed(seed)
    rng = np.random.default_rng(seed)
    data = build_dataset(cfg.dataloader, split="train")
    parts, manifest = split_episodes(data, seed=int(cfg.project.seed))
    expected = json.loads(Path(cfg.dataloader.episode_split_manifest).read_text())["base"]
    if manifest != expected:
        raise ValueError("Policy episode split differs from the teacher split manifest")
    samples, task_windows = [], {}
    for bucket in parts["train"].datasets:
        windows = defaultdict(list)
        for index, (episode, start) in enumerate(bucket._window_index):
            if start + bucket._raw_window_len <= bucket._episode_lengths[episode]:
                windows[episode].append(index)
        episode = int(rng.choice(sorted(windows)))
        samples.append(bucket[int(rng.choice(windows[episode]))])
        task_windows[bucket.task_name] = (bucket, windows)
    rng.shuffle(samples)
    if max_tasks is not None:
        samples = samples[:max_tasks]
    if num_samples is not None:
        tasks = [sample["task_name"] for sample in samples]
        while len(samples) < num_samples:
            for task in rng.permutation(tasks):
                if len(samples) == num_samples:
                    break
                bucket, windows = task_windows[task]
                episode = int(rng.choice(sorted(windows)))
                samples.append(bucket[int(rng.choice(windows[episode]))])
        samples = samples[:num_samples]
        rng.shuffle(samples)
    identities = [
        {key: sample[key] for key in ("task_name", "episode_path", "start_frame", "prompt")}
        for sample in samples
    ]
    return samples, identities


def gram_statistics(gram):
    matrix = np.asarray(gram, dtype=np.float64)
    norms = np.sqrt(np.maximum(np.diag(matrix), 0))
    cosine, angles = [], []
    for i in range(len(norms)):
        cos_row, angle_row = [], []
        for j in range(len(norms)):
            if norms[i] == 0 or norms[j] == 0:
                cos_row.append(None)
                angle_row.append(None)
            else:
                value = float(np.clip(matrix[i, j] / (norms[i] * norms[j]), -1, 1))
                cos_row.append(value)
                angle_row.append(float(np.degrees(np.arccos(value))))
        cosine.append(cos_row)
        angles.append(angle_row)
    return {"norms": norms.tolist(), "cosine": cosine, "angles_degrees": angles, "gram": matrix.tolist()}


def gradient_grams(parameters, gradients, device):
    grams = {name: torch.zeros(3, 3, dtype=torch.float64, device=device)
             for name in ("all", "video", "action", "other")}
    for index, (name, parameter) in enumerate(parameters):
        group = ("video" if name.startswith("video_backbone.") else
                 "action" if name.startswith("action_backbone.") else "other")
        vector = torch.stack([
            torch.zeros(parameter.numel(), dtype=torch.float32, device=device)
            if row[index] is None else row[index].to(device=device, dtype=torch.float32).flatten()
            for row in gradients
        ])
        matrix = (vector @ vector.T).double()
        grams[group] += matrix
        grams["all"] += matrix
        for row in gradients:
            row[index] = None
        del vector, matrix
    return {name: gram_statistics(gram.cpu().numpy()) for name, gram in grams.items()}


def accumulate_gradients(accumulator, gradients, weight):
    for index, gradient in enumerate(gradients):
        if gradient is None:
            continue
        value = gradient.detach().cpu()
        if accumulator[index] is None:
            accumulator[index] = value.to(dtype=torch.float32, copy=True).mul_(weight)
        else:
            accumulator[index].add_(value, alpha=weight)


def probe_timesteps(sigmas, requested_sigma, training_boundaries, active_interval):
    if requested_sigma is None:
        return None, None, training_boundaries
    timestep_id = int((sigmas - requested_sigma).abs().argmin())
    actual_sigma = float(sigmas[timestep_id])
    if not active_interval[0] <= actual_sigma <= active_interval[1]:
        raise ValueError(f"Requested sigma {requested_sigma} falls outside the consistency active interval")
    lower, upper = (timestep_id + 0.25) / len(sigmas), (timestep_id + 1.25) / len(sigmas)
    assert int(lower * len(sigmas)) == timestep_id and int(upper * len(sigmas)) == timestep_id + 1
    return timestep_id, actual_sigma, (lower, upper)


def captured_objectives(captured, active_count, weights):
    fm = weights["video_fm"] * captured["video_fm"] + weights["action_fm"] * captured["action_fm"]
    if active_count == 0:
        captured["idm"] = captured["fdm"] = fm * 0
    return {"fm": fm, "idm": weights["idm"] * captured["idm"], "fdm": weights["fdm"] * captured["fdm"]}


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
    temporary.replace(path)


def distribution(values):
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if len(values) == 0:
        return {"count": 0, **dict.fromkeys(("mean", "median", "std", "min", "max", "p10", "p90"))}
    return {"count": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
            "std": float(values.std()), "min": float(values.min()), "max": float(values.max()),
            "p10": float(np.quantile(values, 0.1)), "p90": float(np.quantile(values, 0.9))}


def vector_norms(grams, coefficients):
    coefficients = np.asarray(coefficients, dtype=np.float64)
    return np.sqrt(np.maximum(np.einsum("i,nij,j->n", coefficients, grams, coefficients), 0))


def angle_summary(grams, first, second):
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    denominators = vector_norms(grams, first) * vector_norms(grams, second)
    valid = denominators > 0
    dots = np.einsum("i,nij,j->n", first, grams, second)
    cosines = np.clip(dots[valid] / denominators[valid], -1, 1)
    return {"valid_count": int(valid.sum()), "undefined_count": int((~valid).sum()),
            "angles_degrees": distribution(np.degrees(np.arccos(cosines))),
            "mean_cosine": float(cosines.mean()) if len(cosines) else None,
            "negative_cosine_fraction": float((cosines < 0).mean()) if len(cosines) else None}


def ratio_summary(numerator, denominator):
    valid = denominator > 0
    active = valid & (numerator > 0)
    return {"including_zeros": distribution(numerator[valid] / denominator[valid]),
            "active_only": distribution(numerator[active] / denominator[active]),
            "undefined_count": int((~valid).sum())}


def summarize_group(measurements, group, alternating):
    grams = np.asarray([measurement["groups"][group]["gram"] for measurement in measurements],
                       dtype=np.float64).reshape(-1, 3, 3)
    vectors = np.eye(3)
    norms = [vector_norms(grams, vector) for vector in vectors]
    consistency = (0, 1, 1)
    consistency_norm = vector_norms(grams, consistency)
    denominator = norms[1] + norms[2]
    active = denominator > 0
    both_active = (norms[1] > 0) & (norms[2] > 0)
    totals = {"fm_plus_idm_plus_fdm": {
        "coefficients": [1, 1, 1],
        "role": ("hypothetical simultaneous objective gradient before optimizer" if alternating else
                 "joint objective gradient before optimizer"),
    }}
    if alternating:
        totals.update({"fm_plus_idm": {"coefficients": [1, 1, 0],
                                       "role": "alternating IDM objective gradient before optimizer"},
                       "fm_plus_fdm": {"coefficients": [1, 0, 1],
                                       "role": "alternating FDM objective gradient before optimizer"}})
    for value in totals.values():
        coefficients = value["coefficients"]
        value["angle_vs_fm"] = angle_summary(grams, coefficients, vectors[0])
        value["norm_ratio_vs_fm"] = ratio_summary(vector_norms(grams, coefficients), norms[0])
    return {
        "measurement_count": len(measurements),
        "pairs": {f"{first}_vs_{second}": angle_summary(grams, vectors[i], vectors[j])
                  for first, second, i, j in (("fm", "idm", 0, 1), ("fm", "fdm", 0, 2),
                                             ("idm", "fdm", 1, 2))},
        "norms": {name: {"zero_count": int((norm == 0).sum()), "distribution": distribution(norm)}
                  for name, norm in zip(("fm", "idm", "fdm"), norms)},
        "norm_ratios": {"idm_over_fm": ratio_summary(norms[1], norms[0]),
                        "fdm_over_fm": ratio_summary(norms[2], norms[0])},
        "idm_plus_fdm": {
            "angle_vs_fm": angle_summary(grams, consistency, vectors[0]),
            "norm_ratio_vs_fm": ratio_summary(consistency_norm, norms[0]),
            "cancellation_coefficient": distribution(consistency_norm[active] / denominator[active]),
            "cancellation_both_active": distribution(consistency_norm[both_active] / denominator[both_active]),
            "cancellation_undefined_count": int((~active).sum()),
        },
        "total_update_gradients": totals,
    }


def summarize_reports(paths):
    summary = {
        "scope": "Paired, task-balanced clean50 training windows; timestep sampling mode and scope are specified for each run",
        "statistics_unit": "One paired effective batch per probe; all_sigmas pools the available probes equally",
        "cancellation_definition": "norm(g_idm + g_fdm) / (norm(g_idm) + norm(g_fdm)); 0 = equal opposite vectors; 1 = same direction or only one active; equal-norm orthogonal vectors = 1/sqrt(2); both zero = undefined",
        "total_gradient_definition": "Objective gradients before the optimizer; these do not include Adam preconditioning, clipping, or weight decay",
        "norm_ratio_active_only_definition": "Numerator and denominator gradient norms are both positive",
        "loss_order": ["fm", "idm", "fdm"],
        "runs": [],
    }
    for path in paths:
        report = json.loads(path.read_text())
        if report["loss_order"] != summary["loss_order"]:
            raise ValueError(f"Unexpected gradient order in {path}")
        measurements = report["measurements"]
        batches = (len(report["samples"]) + report["batch_size"] - 1) // report["batch_size"]
        alternating = report["consistency_config"].get("update_mode", "joint") == "alternating"
        sampling_mode = report.get("sampling_mode", "fixed_sigma")
        run = {
            "source_report": str(path.resolve()), "checkpoint": report["checkpoint"],
            "teacher": report["teacher"], "status": report["status"],
            "consistency_config": report["consistency_config"], "loss_weights": report["loss_weights"],
            "task_windows": len(report["samples"]), "batch_size": report["batch_size"],
            "distinct_tasks": len({sample["task_name"] for sample in report["samples"]}),
            "micro_batch_size": report.get("micro_batch_size", report["batch_size"]),
            "accumulation_steps": report.get("accumulation_steps", 1),
            "sampling_mode": sampling_mode,
            "sampling_scope": (
                "Training timestep bounds with independent per-sample random timesteps; includes inactive consistency samples; equal-weight per-microbatch objectives reproduce rank averaging when microbatch sizes are equal"
                if sampling_mode == "training_timesteps" else
                "Equal-weight probes conditioned on fixed sigmas inside the consistency active interval; not the training timestep distribution"
            ),
            "expected_paired_batches_per_sigma": batches,
            "expected_measurements": batches * len(report["requested_sigmas"]),
            "completed_measurements": len(measurements), "requested_sigmas": report["requested_sigmas"],
            "parameter_counts": report["parameter_counts"], "groups": {},
        }
        for group in report["parameter_counts"]:
            run["groups"][group] = {
                "all_sigmas": summarize_group(measurements, group, alternating),
                "by_requested_sigma": {
                    str(sigma): summarize_group(
                        [item for item in measurements if item["requested_sigma"] == sigma], group, alternating)
                    for sigma in report["requested_sigmas"]
                },
            }
        summary["runs"].append(run)
    return summary


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--report", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.12, 0.25, 0.38])
    parser.add_argument("--training-timesteps", action="store_true")
    parser.add_argument("--max-tasks", type=int)
    args = parser.parse_args()
    if args.report:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_report(args.output, summarize_reports(args.report))
        print("SUMMARY", args.output, flush=True)
        return
    if (args.batch_size < 1 or args.accumulation_steps < 1
            or (args.max_tasks is not None and args.max_tasks < 1)
            or (args.num_samples is not None and args.num_samples < 1)):
        parser.error("batch size, accumulation steps, max tasks and num samples must be positive")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    checkpoint = args.checkpoint.resolve()
    cfg = OmegaConf.load(checkpoint.parent / "config.yaml")
    samples, identities = select_samples(cfg, args.seed, args.max_tasks, args.num_samples)
    effective_batch_size = args.batch_size * args.accumulation_steps
    print("LOAD", checkpoint, "samples", len(samples), "effective_batch_size", effective_batch_size, flush=True)
    cfg, model = load_from_checkpoint_dir(str(checkpoint.parent), ckpt_name=checkpoint.name, device="cuda:0")
    model.train()
    for name in cfg.model.freeze:
        model.freeze_modules([name], no_grad=name not in ("video_backbone.vae", "video_backbone.video_encoder"))
    model.init_training_schedulers(1000)
    model.set_training_runtime(use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False)
    if not any(p.requires_grad for p in model.video_backbone.text_encoder.parameters()):
        model.video_backbone.train_prompt_cache = {}
    source = str(cfg.consistency.get("source", "noise"))
    if source == "contrastive":
        from openwam.model.consistency.contrastive_loss import ContrastiveConsistencyLoss as ConsistencyLoss
    else:
        from openwam.model.consistency.loss import ConsistencyLoss
    teacher = ConsistencyLoss(cfg.consistency, model.device)
    if teacher.source not in ("interpolated", "contrastive"):
        raise ValueError("This probe requires the interpolated or contrastive consistency objective")
    parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    parameter_counts = dict.fromkeys(("all", "video", "action", "other"), 0)
    for name, parameter in parameters:
        group = ("video" if name.startswith("video_backbone.") else
                 "action" if name.startswith("action_backbone.") else "other")
        parameter_counts[group] += parameter.numel()
        parameter_counts["all"] += parameter.numel()
    captured = {}
    for key, method in (("video_fm", "_compute_video_loss"), ("action_fm", "_compute_action_loss")):
        original = getattr(model, method)

        def capture(*positional, original=original, key=key, **kwargs):
            value = original(*positional, **kwargs)
            captured[key] = value
            if key == "video_fm":
                captured["video_timestep_ids"] = positional[2].detach().cpu().clone()
            return value

        setattr(model, method, capture)

    def capture_teacher(module, inputs, output):
        captured["idm"], captured["fdm"] = output

    teacher.register_forward_hook(capture_teacher)
    names = ["fm", "idm", "fdm"]
    report = {
        "checkpoint": str(checkpoint),
        "teacher": str(Path(cfg.consistency.checkpoint).resolve()),
        "seed": args.seed,
        "batch_size": effective_batch_size,
        "micro_batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "loss_order": names,
        "loss_weights": {"video_fm": float(cfg.training.lambda_video),
                         "action_fm": float(cfg.training.lambda_action),
                         "idm": teacher.lambda_idm, "fdm": teacher.lambda_fdm},
        "consistency_config": OmegaConf.to_container(cfg.consistency, resolve=True),
        "parameter_counts": parameter_counts,
        "samples": identities,
        "sampling_mode": "training_timesteps" if args.training_timesteps else "fixed_sigma",
        "sampling_scope": (
            "Task-balanced complete 33-frame windows from the clean50 training episode split; independent per-sample training timesteps with the saved training bounds; weighted microbatch gradients accumulated before computing angles"
            if args.training_timesteps else
            "Task-balanced complete 33-frame windows from the clean50 training episode split; fixed sigma conditioned within consistency active interval; weighted microbatch gradients accumulated before computing angles"
        ),
        "training_timestep_boundaries": [float(cfg.training.min_timestep_boundary),
                                         float(cfg.training.max_timestep_boundary)],
        "mode": "train; no optimizer or parameter updates; BF16 microbatch gradients accumulated in FP32 on CPU; FP32 per-parameter dot products accumulated in FP64; all trainable parameters",
        "requested_sigmas": [None] if args.training_timesteps else args.sigmas,
        "measurements": [],
        "status": "running",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.output, report)
    sigmas = model.video_backbone.scheduler.sigmas.cpu()
    for requested_sigma in report["requested_sigmas"]:
        timestep_id, actual_sigma, (lower, upper) = probe_timesteps(
            sigmas, requested_sigma, report["training_timestep_boundaries"],
            (teacher.sigma_min, teacher.sigma_max))
        for batch_index, start in enumerate(range(0, len(samples), effective_batch_size)):
            batch = samples[start:start + effective_batch_size]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            gradients = [[None] * len(parameters) for _ in names]
            loss_values, raw_fm, metrics = defaultdict(float), defaultdict(float), defaultdict(float)
            microbatches = []
            for micro_index, micro_start in enumerate(range(0, len(batch), args.batch_size)):
                microbatch = batch[micro_start:micro_start + args.batch_size]
                weight = len(microbatch) / len(batch)
                micro_started = time.monotonic()
                noise_seed = args.seed + batch_index * args.accumulation_steps + micro_index
                torch.manual_seed(noise_seed)
                inputs = model.prepare_inputs(microbatch)
                torch.manual_seed(noise_seed)
                inputs.update(min_timestep_boundary=lower, max_timestep_boundary=upper)
                teacher.metrics.clear()
                result = model.compute_loss(consistency=teacher, consistency_mode="joint",
                                            lambda_video=float(cfg.training.lambda_video),
                                            lambda_action=float(cfg.training.lambda_action), **inputs)
                actual_ids = captured["video_timestep_ids"]
                effective_sigmas = sigmas[actual_ids].to(dtype=model.dtype)
                active_count = int(((effective_sigmas >= teacher.sigma_min)
                                    & (effective_sigmas <= teacher.sigma_max)).sum())
                losses = captured_objectives(captured, active_count, report["loss_weights"])
                current_losses = {name: float(value.detach()) for name, value in losses.items()}
                for name, value in current_losses.items():
                    loss_values[name] += weight * value
                for name in ("video_fm", "action_fm"):
                    raw_fm[name] += weight * float(captured[name].detach())
                for name, value in teacher.metrics.items():
                    metrics[name] += weight * float(value)
                print("FORWARD", "sigma", actual_sigma, "batch", batch_index + 1,
                      "micro", micro_index + 1, "active", active_count, "/", len(microbatch),
                      current_losses, flush=True)
                if args.training_timesteps:
                    print("TIMESTEPS", "micro", micro_index + 1, "ids", actual_ids.tolist(),
                          "effective_sigmas", effective_sigmas.tolist(), flush=True)
                for index, name in enumerate(names):
                    gradient = torch.autograd.grad(losses[name], [p for _, p in parameters],
                                                   retain_graph=index < len(names) - 1, allow_unused=True)
                    accumulate_gradients(gradients[index], gradient, weight)
                    del gradient
                    print("BACKWARD", name, "sigma", actual_sigma, "batch", batch_index + 1,
                          "micro", micro_index + 1, flush=True)
                torch.cuda.synchronize()
                microbatches.append({
                    "micro_index": micro_index, "batch_size": len(microbatch), "weight": weight,
                    "sample_indices": list(range(start + micro_start, start + micro_start + len(microbatch))),
                    "noise_seed": noise_seed, "seconds": time.monotonic() - micro_started,
                    "actual_timestep_ids": actual_ids.tolist(), "effective_sigmas": effective_sigmas.tolist(),
                    "consistency_active_samples": active_count,
                    "teacher_metrics": {name: float(value) for name, value in teacher.metrics.items()},
                })
                del result, losses, inputs
                captured.clear()
                print("ACCUMULATED", "sigma", actual_sigma, "batch", batch_index + 1,
                      "samples", micro_start + len(microbatch), "/", len(batch), flush=True)
            groups = gradient_grams(parameters, gradients, model.device)
            torch.cuda.synchronize()
            measurement = {
                "requested_sigma": requested_sigma, "sigma": actual_sigma,
                "effective_sigma": (None if timestep_id is None else float(sigmas[timestep_id].to(dtype=model.dtype))),
                "timestep_id": timestep_id,
                "batch_index": batch_index, "batch_size": len(batch),
                "sample_indices": list(range(start, start + len(batch))),
                "micro_noise_seeds": [micro["noise_seed"] for micro in microbatches],
                "microbatches": microbatches, "losses": dict(loss_values), "raw_fm_losses": dict(raw_fm),
                "consistency_active_samples": sum(micro["consistency_active_samples"] for micro in microbatches),
                "teacher_metrics": metrics, "groups": groups,
                "seconds": time.monotonic() - started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            report["measurements"].append(measurement)
            write_report(args.output, report)
            print("SAVED", len(report["measurements"]), "seconds", round(measurement["seconds"], 2),
                  "angles", groups["all"]["angles_degrees"], flush=True)
            del gradients, groups
    report["status"] = "complete"
    write_report(args.output, report)
    print("DONE", args.output, flush=True)


if __name__ == "__main__":
    main()
