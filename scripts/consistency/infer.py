from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from openwam.model.consistency.data import (
    LiberoConsistencyConfig,
    RoboTwinConsistencyConfig,
    build_libero_dataset,
    build_robotwin_dataset,
    build_loader,
    split_episodes,
    transition_batch,
)
from openwam.model.consistency.features import build_feature_encoder
from openwam.model.consistency.geolam import GeoLAMFDM, GeoLAMIDM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--feature-backend", choices=("dinov3", "patch"))
    parser.add_argument("--feature-model-path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batches", type=int, default=0, help="0 evaluates the full split")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved = checkpoint["args"]
    if "splits" not in checkpoint:
        raise ValueError("checkpoint has no episode split manifest; it cannot be used for held-out evaluation")
    if saved.get("dataset_type", "libero") == "robotwin":
        dataset = build_robotwin_dataset(RoboTwinConsistencyConfig(
            dataset_dir=args.dataset_dir, normalization_stats_path=saved["normalization_stats_path"],
        ), split="train")
    else:
        dataset = build_libero_dataset(LiberoConsistencyConfig(dataset_dir=args.dataset_dir), split="train")
    datasets, manifest = split_episodes(dataset, saved["val_ratio"], saved["test_ratio"], saved["seed"])
    if manifest != checkpoint["splits"]["base"]:
        raise ValueError("dataset split manifest differs from the checkpoint")
    feature_backend = args.feature_backend or saved["feature_backend"]
    feature_model_path = args.feature_model_path or saved.get("feature_model_path")
    if feature_model_path is None and feature_backend == "dinov3":
        feature_model_path = str(
            Path(__file__).resolve().parents[2] / "assets/visual_encoder_ckpt/dinov3-vitb16-pretrain-lvd1689m"
        )
    models = {}
    kwargs = {
        "feature_dim": int(saved["feature_dim"]),
        "state_dim": int(saved["state_dim"]),
        "action_dim": int(saved.get("action_dim", 10)),
        "action_horizon": int(saved.get("action_horizon", 4)),
        "num_tokens": int(saved["num_tokens"]),
        "heads": int(saved["heads"]),
        "state_depth": int(saved["state_depth"]),
    }
    if "idm" in checkpoint["models"]:
        models["idm"] = GeoLAMIDM(
            **kwargs, idm_depth=int(saved["idm_depth"]), query_depth=int(saved["query_depth"])
        ).to(device)
    if "fdm" in checkpoint["models"]:
        models["fdm"] = GeoLAMFDM(
            **kwargs,
            fdm_depth=int(saved["fdm_depth"]),
            self_attn_every=int(saved["fdm_self_attn_every"]),
        ).to(device)
    for name, model in models.items():
        model.load_state_dict(checkpoint["models"][name])
        model.eval()
    del checkpoint
    encoder = build_feature_encoder(
        feature_backend,
        model_path=feature_model_path,
        feature_dim=int(saved["feature_dim"]),
        num_tokens=int(saved["num_tokens"]),
        image_size=int(saved["feature_image_size"]),
        device=device,
    )
    loader = build_loader(datasets[args.split], args.batch_size, args.workers, False, encoder.preprocess)
    totals = {name: 0.0 for name in models}
    count = 0
    records = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if args.batches and batch_index >= args.batches:
                break
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                features = encoder(batch["images"]).reshape(-1, 9, int(saved["num_tokens"]), int(saved["feature_dim"]))
            transitions = transition_batch(features, batch["actions"], batch["action_masks"], batch["video_masks"])
            if transitions["current"].shape[0] == 0:
                continue
            size = int(transitions["current"].shape[0])
            record = {"batch": batch_index, "transitions": size}
            if "idm" in models:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = models["idm"](transitions["current"], transitions["future"])
                loss = torch.mean((output.actions.float() - transitions["actions"].float()) ** 2)
                totals["idm"] += float(loss) * size
                record["idm_mse"] = float(loss)
                record["idm_ade"] = float(
                    torch.linalg.vector_norm(output.actions - transitions["actions"], dim=-1).mean()
                )
            if "fdm" in models:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = models["fdm"](transitions["current"], transitions["actions"])
                loss = torch.mean((output.predicted_features.float() - transitions["future"].float()) ** 2)
                totals["fdm"] += float(loss) * size
                record["fdm_mse"] = float(loss)
            records.append(record)
            count += size
    if count == 0:
        raise ValueError("evaluation split has no valid transitions")
    result = {
        "split": args.split,
        "batches": len(records),
        "transitions": count,
        **{f"{name}_mean": value / count for name, value in totals.items()},
        "records": records,
    }
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
