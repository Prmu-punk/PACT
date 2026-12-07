#!/usr/bin/env python3
"""4-GPU DDP Joint Video (LoRA) + Action DiffusionNFT trainer for WAM.

Supports clean 2-arm ablation on identical candidate buffers:
  - --score-mode progress_only   : Robometer-4B p_end only (NO Consistency Teacher)
  - --score-mode prog_top_k_lift : prefix8 Prog Top-3 -> Action-Video Lift + Lift-gated Video NFT

Zero extra VRAM for ref_video_backbone: toggling LoRA scale 0.0 / 1.0 gives exact
pi_0 reference video velocity without duplicating the 5B Wan2.2 backbone.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

PROJECT_ROOT = Path("/workspace/ly/OpenWAM")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))
sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/experiments/wam_rl_nft"))

from openwam.deploy.model_loader import load_from_checkpoint_dir
from openwam.model.consistency.contrastive_loss import EEF20_FROM_UNIFIED80
from train_diffusion_nft import (
    apply_action_delta,
    compute_group_weights,
    save_action_delta_checkpoint,
)

EEF20_IDX = list(EEF20_FROM_UNIFIED80)


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper with toggleable scale (0.0 -> exact frozen base)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.active_scale = 1.0

        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active_scale != 0.0:
            delta = (x @ self.lora_A.t()) @ self.lora_B.t()
            out = out + delta * (self.scaling * self.active_scale)
        return out


def inject_video_dit_lora(
    arch: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    target_suffixes: tuple[str, ...] = (
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.o",
        "cross_attn.q",
        "cross_attn.k",
        "cross_attn.v",
        "cross_attn.o",
    ),
) -> list[tuple[str, LoRALinear]]:
    """Attach LoRALinear to Wan2.2 DiT attention projections inside video_backbone.dit.blocks."""
    dit = arch.video_backbone.dit
    injected: list[tuple[str, LoRALinear]] = []
    for name, module in list(dit.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not name.startswith("blocks."):
            continue
        if not any(name.endswith(suf) for suf in target_suffixes):
            continue
        parent_name, attr = name.rsplit(".", 1)
        parent = dit.get_submodule(parent_name)
        wrapped = LoRALinear(module, rank=rank, alpha=alpha)
        setattr(parent, attr, wrapped)
        injected.append((f"video_backbone.dit.{name}", wrapped))
    return injected


def set_lora_scale(injected: list[tuple[str, LoRALinear]], scale: float) -> None:
    for _, mod in injected:
        mod.active_scale = scale


def save_video_lora_checkpoint(
    out_ckpt_dir: Path,
    injected: list[tuple[str, LoRALinear]],
    rank: int,
    alpha: float,
    filename: str = "video_lora.safetensors",
) -> Path:
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for full_name, mod in injected:
        sd[f"{full_name}.lora_A"] = mod.lora_A.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        sd[f"{full_name}.lora_B"] = mod.lora_B.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    out_sf = out_ckpt_dir / filename
    save_file(sd, str(out_sf), metadata={"rank": str(rank), "alpha": str(alpha)})
    size_mb = out_sf.stat().st_size / (1024**2)
    print(f"[joint-nft] Saved video LoRA {out_sf} ({len(sd)} tensors, {size_mb:.1f} MB)", flush=True)
    return out_sf


def apply_video_lora_merge(arch: nn.Module, lora_path: str | Path | None) -> None:
    """Merge saved video_lora.safetensors directly into video_backbone.dit Linear weights in-place."""
    if not lora_path:
        return
    p = Path(lora_path)
    if not p.exists():
        raise FileNotFoundError(f"Video LoRA checkpoint not found: {p}")
    sd: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        rank = int(meta.get("rank", "16"))
        alpha = float(meta.get("alpha", "16.0"))
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    scale = alpha / float(rank)
    merged = 0
    with torch.no_grad():
        for k in list(sd.keys()):
            if not k.endswith(".lora_A"):
                continue
            prefix = k[: -len(".lora_A")]
            lora_A = sd[k]
            lora_B = sd[f"{prefix}.lora_B"]
            mod = arch.get_submodule(prefix)
            if not isinstance(mod, nn.Linear):
                raise RuntimeError(f"Expected nn.Linear at {prefix}, got {type(mod)}")
            delta_w = (lora_B.float() @ lora_A.float()) * scale
            mod.weight.data.add_(delta_w.to(device=mod.weight.device, dtype=mod.weight.dtype))
            merged += 1
    print(f"[joint-nft] Merged {merged} video LoRA layers (rank={rank}, alpha={alpha}) from {p}", flush=True)


def compute_progress_only_weights(p_end: torch.Tensor) -> torch.Tensor | None:
    """Map Robometer-4B p_end alone -> NFT weights in [0, 1] (NO Consistency Teacher)."""
    if p_end.std().item() < 1e-5:
        return None
    z_p = (p_end - p_end.mean()) / (p_end.std() + 1e-5)
    return (0.5 + 0.5 * z_p).clamp(0.0, 1.0)


def estimate_global_reward_scales(
    pt_files: list[Path],
    prog_weight: float = 0.5,
    z_mult: float = 2.0,
) -> tuple[float, float, float]:
    """Compute buffer-wide within-group centered stds for original DiffusionNFT / Dr. GRPO scaling."""
    dp_list, dl_list = [], []
    for pf in pt_files:
        cand = torch.load(pf, map_location="cpu", weights_only=False)
        p_end = cand["p_end"].float()
        comb_lift = cand["comb_lift"].float()
        dp_list.append(p_end - p_end.mean())
        dl_list.append(comb_lift - comb_lift.mean())
    all_dp = torch.cat(dp_list)
    all_dl = torch.cat(dl_list)
    std_p = max(float(all_dp.std(unbiased=False).item()), 1e-4)
    std_l = max(float(all_dl.std(unbiased=False).item()), 1e-4)
    all_adv = all_dl / std_l + prog_weight * (all_dp / std_p)
    z_scale = max(z_mult * float(all_adv.std(unbiased=False).item()), 1e-4)
    return std_p, std_l, z_scale


def compute_global_std_weights(
    p_end: torch.Tensor,
    comb_lift: torch.Tensor,
    std_p: float,
    std_l: float,
    z_scale: float,
    prog_weight: float = 0.5,
) -> torch.Tensor:
    """Original DiffusionNFT / Dr. GRPO global-scale optimality weights (NO group-std division).
    Low-variance / near-tied groups automatically shrink toward w=0.5 (zero false negative push).
    """
    dp = (p_end - p_end.mean()) / max(std_p, 1e-4)
    dl = (comb_lift - comb_lift.mean()) / max(std_l, 1e-4)
    adv = dl + prog_weight * dp
    return (0.5 + 0.5 * (adv / max(z_scale, 1e-4)).clamp(-1.0, 1.0))


def run_forward_both(
    arch,
    *,
    noisy_video: torch.Tensor,
    noisy_actions: torch.Tensor,
    video_timesteps: torch.Tensor,
    action_timesteps: torch.Tensor,
    first_frame_latents: torch.Tensor,
    context: torch.Tensor,
    seq_lens: torch.Tensor,
    proprio: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run DualSystem joint forward and return (video_pred, action_pred)."""
    video_pred, action_pred = arch(
        noisy_actions,
        action_timesteps,
        proprio=proprio,
        latents=noisy_video,
        first_frame_latents=first_frame_latents,
        context=context,
        seq_lens=seq_lens,
        timestep=video_timesteps,
    )
    return video_pred, action_pred


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt-dir", type=str, required=True)
    p.add_argument("--ckpt-name", type=str, default="checkpoint_best.safetensors")
    p.add_argument("--buffer-dirs", type=str, nargs="+", required=True)
    p.add_argument("--out-ckpt-dir", type=str, required=True)
    p.add_argument("--score-mode", type=str, choices=["progress_only", "consistency_only", "prog_top_k_lift"], required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr-action", type=float, default=2e-5)
    p.add_argument("--lr-video", type=float, default=5e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta-action", type=float, default=0.5)
    p.add_argument("--beta-video", type=float, default=0.5)
    p.add_argument("--lambda-anchor-action", type=float, default=0.05)
    p.add_argument("--lambda-anchor-video", type=float, default=0.25)
    p.add_argument("--video-loss-weight", type=float, default=0.5)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--per-trans-alpha", type=float, default=0.0)
    p.add_argument("--lift-gate-min", type=float, default=0.0)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--weight-norm-mode", type=str, choices=["group_std", "global_std"], default="group_std")
    p.add_argument("--global-prog-weight", type=float, default=0.5)
    p.add_argument("--global-z-mult", type=float, default=2.0)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--sft-anchor-ckpt-dir", type=str, default="")
    p.add_argument("--lambda-sft-l2", type=float, default=0.0)
    p.add_argument("--use-adaptive-weight", action="store_true")
    p.add_argument("--decoupled-va-weights", action="store_true")
    p.add_argument("--asymmetric-loss-gate", action="store_true")
    p.add_argument("--enable-decoupled-cross-kv", action="store_true")
    p.add_argument("--cross-kv-rank", type=int, default=4)
    p.add_argument("--cross-kv-init-bias", type=float, default=-2.0)
    p.add_argument("--lr-cross-kv", type=float, default=1e-3)
    p.add_argument("--enable-bridge-expert", action="store_true")
    p.add_argument("--bridge-tokens", type=int, default=8)
    p.add_argument("--bridge-dim", type=int, default=48)
    p.add_argument("--lr-bridge", type=float, default=1e-3)
    p.add_argument("--lambda-bridge-rw", type=float, default=0.05)
    p.add_argument("--bridge-rw-sigma-max", type=float, default=1.0)
    p.add_argument("--bridge-rw-low-noise-power", type=float, default=0.0)
    p.add_argument("--enable-cross-modal-repa", action="store_true")
    p.add_argument("--repa-teacher-ckpt", type=str, default="")
    p.add_argument("--repa-layer", type=int, default=9)
    p.add_argument("--lambda-repa-a", type=float, default=0.001)
    p.add_argument("--lambda-repa-v", type=float, default=0.001)
    p.add_argument("--lr-repa", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    args = p.parse_args()

    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        local_rank = 0
        device = torch.device("cuda:0")

    random.seed(args.seed + rank * 1009)
    torch.manual_seed(args.seed + rank * 1009)

    pt_files: list[Path] = []
    for bd in args.buffer_dirs:
        pt_files.extend(sorted(Path(bd).glob("*.pt")))
    if not pt_files:
        raise FileNotFoundError(f"No .pt group files found in {args.buffer_dirs}")
    if rank == 0:
        print(
            f"[joint-nft][{args.score_mode}] Found {len(pt_files)} candidate groups | world_size={world_size} "
            f"| weight_norm={args.weight_norm_mode} | ema_decay={args.ema_decay}",
            flush=True,
        )

    global_scales: list[tuple[float, float, float] | None] = [None]
    if args.weight_norm_mode == "global_std":
        if rank == 0:
            global_scales[0] = estimate_global_reward_scales(
                pt_files, prog_weight=args.global_prog_weight, z_mult=args.global_z_mult
            )
            print(
                f"[joint-nft][global_std] std_p={global_scales[0][0]:.5f} "
                f"std_l={global_scales[0][1]:.5f} z_scale={global_scales[0][2]:.5f}",
                flush=True,
            )
        if distributed:
            dist.broadcast_object_list(global_scales, src=0)

    _, arch = load_from_checkpoint_dir(args.init_ckpt_dir, device=str(device), ckpt_name=args.ckpt_name)
    dtype = arch.dtype
    vb = arch.video_backbone
    action_scheduler = arch.action_backbone.scheduler
    shift_a = float(getattr(arch.action_backbone, "shift_action", 5.0) or 5.0)
    shift_v = float(getattr(vb, "shift_video", shift_a) or shift_a)
    vb.scheduler.set_timesteps(1000, shift=shift_v, training=True)
    action_scheduler.set_timesteps(1000, shift=shift_a, training=True)

    # Freeze everything first
    for param in arch.parameters():
        param.requires_grad = False

    # Enable gradient checkpointing on Wan2.2 DiT if supported (saves VRAM during video backward)
    if hasattr(vb.dit, "use_gradient_checkpointing"):
        vb.dit.use_gradient_checkpointing = True
    if hasattr(vb.dit, "gradient_checkpointing"):
        vb.dit.gradient_checkpointing = True

    # Inject Video DiT LoRA (trainable)
    video_lora_modules = inject_video_dit_lora(arch, rank=args.lora_rank, alpha=args.lora_alpha)

    # Unfreeze ActionDiT + ProprioEncoder
    for param in arch.action_backbone.parameters():
        param.requires_grad = True
    if getattr(arch, "proprio_encoder", None) is not None:
        for param in arch.proprio_encoder.parameters():
            param.requires_grad = True

    # Frozen reference copies for ActionDiT + ProprioEncoder (Video uses lora_scale=0.0 -> 0 extra VRAM!)
    ref_action_backbone = copy.deepcopy(arch.action_backbone).eval()
    for param in ref_action_backbone.parameters():
        param.requires_grad = False
    ref_proprio_encoder = (
        copy.deepcopy(arch.proprio_encoder).eval() if getattr(arch, "proprio_encoder", None) is not None else None
    )
    if ref_proprio_encoder is not None:
        for param in ref_proprio_encoder.parameters():
            param.requires_grad = False

    ema_lora: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if args.ema_decay > 0.0:
        ema_lora = [(m.lora_A.detach().clone(), m.lora_B.detach().clone()) for _, m in video_lora_modules]

    sft_action_backbone = None
    sft_proprio_encoder = None
    if args.sft_anchor_ckpt_dir and Path(args.sft_anchor_ckpt_dir).resolve() != Path(args.init_ckpt_dir).resolve():
        sft_ckpt_path = Path(args.sft_anchor_ckpt_dir) / args.ckpt_name
        sft_action_backbone = copy.deepcopy(arch.action_backbone).eval()
        for param in sft_action_backbone.parameters():
            param.requires_grad = False
        sft_proprio_encoder = (
            copy.deepcopy(arch.proprio_encoder).eval() if getattr(arch, "proprio_encoder", None) is not None else None
        )
        if sft_proprio_encoder is not None:
            for param in sft_proprio_encoder.parameters():
                param.requires_grad = False
        ab_sd = sft_action_backbone.state_dict()
        pe_sd = sft_proprio_encoder.state_dict() if sft_proprio_encoder is not None else {}
        loaded_ab = loaded_pe = 0
        with safe_open(str(sft_ckpt_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith("action_backbone."):
                    sub = k[len("action_backbone."):]
                    if sub in ab_sd:
                        ab_sd[sub] = sf.get_tensor(k).to(device=device, dtype=ab_sd[sub].dtype)
                        loaded_ab += 1
                elif k.startswith("proprio_encoder.") and sft_proprio_encoder is not None:
                    sub = k[len("proprio_encoder."):]
                    if sub in pe_sd:
                        pe_sd[sub] = sf.get_tensor(k).to(device=device, dtype=pe_sd[sub].dtype)
                        loaded_pe += 1
        sft_action_backbone.load_state_dict(ab_sd, strict=False)
        if sft_proprio_encoder is not None:
            sft_proprio_encoder.load_state_dict(pe_sd, strict=False)
        if rank == 0:
            print(
                f"[joint-nft][sft-vel-anchor] Loaded velocity-space SFT anchor ({loaded_ab} action + {loaded_pe} proprio tensors) from {sft_ckpt_path}",
                flush=True,
            )

    arch.video_backbone.eval()
    arch.action_backbone.train()
    if getattr(arch, "proprio_encoder", None) is not None:
        arch.proprio_encoder.train()

    cross_kv_mod = None
    cross_kv_params: list[nn.Parameter] = []
    if args.enable_decoupled_cross_kv:
        sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/experiments/ar_mot_gate"))
        from decoupled_cross_kv import attach_decoupled_cross_kv

        cross_kv_mod = attach_decoupled_cross_kv(
            arch, rank=args.cross_kv_rank, init_bias=args.cross_kv_init_bias
        )
        cross_kv_params = list(cross_kv_mod.parameters())

    bridge_mod = None
    bridge_params: list[nn.Parameter] = []
    if args.enable_bridge_expert:
        sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/experiments/ar_mot_gate"))
        from bridge_expert_mot import attach_bridge_expert_mot

        bridge_mod = attach_bridge_expert_mot(arch, num_tokens=args.bridge_tokens, d_bridge=args.bridge_dim)
        bridge_params = list(bridge_mod.parameters())

    repa_mod = None
    repa_teacher = None
    repa_params: list[nn.Parameter] = []
    if args.enable_cross_modal_repa:
        if not args.repa_teacher_ckpt:
            raise ValueError("--enable-cross-modal-repa requires --repa-teacher-ckpt")
        sys.path.insert(0, str(PROJECT_ROOT / "ccfa-workfiles/experiments/ar_mot_gate"))
        from cross_modal_repa import attach_cross_modal_repa
        from openwam.model.consistency.contrastive.training import load_teacher

        repa_teacher, _, _ = load_teacher(args.repa_teacher_ckpt, device=device, freeze=True)
        repa_teacher.eval()
        repa_mod = attach_cross_modal_repa(
            arch, proj_dim=int(repa_teacher.config.projection_dim), repa_layer=args.repa_layer
        )
        repa_params = list(repa_mod.parameters())

    action_params = [
        p for n, p in arch.named_parameters()
        if p.requires_grad
        and not n.startswith("video_backbone.")
        and not n.startswith("decoupled_cross_kv.")
        and not n.startswith("bridge_expert.")
        and not n.startswith("cross_modal_repa.")
    ]
    video_params = [p for n, p in arch.named_parameters() if p.requires_grad and n.startswith("video_backbone.")]
    trainable_params = action_params + video_params + cross_kv_params + bridge_params + repa_params
    if rank == 0:
        ckv_msg = f" | CrossKV params: {sum(p.numel() for p in cross_kv_params)/1e6:.2f}M (r={args.cross_kv_rank})" if cross_kv_params else ""
        br_msg = f" | Bridge params: {sum(p.numel() for p in bridge_params)/1e6:.2f}M (M={args.bridge_tokens}, d={args.bridge_dim})" if bridge_params else ""
        repa_msg = f" | REPA proj params: {sum(p.numel() for p in repa_params)/1e6:.2f}M (layer={args.repa_layer}, test-time FREE)" if repa_params else ""
        print(
            f"[joint-nft][{args.score_mode}] Action params: {sum(p.numel() for p in action_params)/1e6:.1f}M | "
            f"Video LoRA params: {sum(p.numel() for p in video_params)/1e6:.2f}M ({len(video_lora_modules)} layers){ckv_msg}{br_msg}{repa_msg}",
            flush=True,
        )

    param_groups = [
        {"params": action_params, "lr": args.lr_action, "base_lr": args.lr_action},
        {"params": video_params, "lr": args.lr_video, "base_lr": args.lr_video},
    ]
    if cross_kv_params:
        param_groups.append({"params": cross_kv_params, "lr": args.lr_cross_kv, "base_lr": args.lr_cross_kv})
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": args.lr_bridge, "base_lr": args.lr_bridge})
    if repa_params:
        param_groups.append({"params": repa_params, "lr": args.lr_repa, "base_lr": args.lr_repa})
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    def lr_mult(step: int) -> float:
        warmup = max(1, int(0.05 * args.steps))
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    eef_idx_t = torch.tensor(EEF20_IDX, device=device, dtype=torch.long)
    num_ts = len(action_scheduler.timesteps)
    metrics_history = []
    t_start = time.monotonic()

    rng = random.Random(args.seed + rank * 7919)
    order = list(range(len(pt_files)))
    rng.shuffle(order)
    cursor = 0

    for step in range(1, args.steps + 1):
        mult = lr_mult(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * mult

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_nft_a = 0.0
        step_nft_v = 0.0
        step_anc_a = 0.0
        step_anc_v = 0.0
        step_vgate = 0.0
        step_br_rw = 0.0
        step_br_pa = 0.0
        step_br_acc = 0.0
        step_br_low_rw = 0.0
        step_br_low_acc = 0.0
        step_br_low_n = 0
        step_br_high_acc = 0.0
        step_br_high_n = 0
        step_repa_cos_a = 0.0
        step_repa_cos_v = 0.0
        valid_accum = 0

        for _ in range(args.grad_accum):
            sample = None
            weights = None
            weights_v = None
            v_gate = 1.0
            for _try in range(10):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                cand = torch.load(pt_files[order[cursor]], map_location="cpu", weights_only=False)
                cursor += 1
                if args.decoupled_va_weights and "w_action" in cand and "w_video" in cand:
                    w = cand["w_action"].float()
                    wv = cand["w_video"].float()
                    v_gate = 1.0
                    sample = cand
                    weights = w.to(device=device, dtype=torch.float32)
                    weights_v = wv.to(device=device, dtype=torch.float32)
                    break
                p_end = cand["p_end"].float()
                comb_lift = cand["comb_lift"].float()
                if args.score_mode == "progress_only":
                    w = compute_progress_only_weights(p_end)
                    v_gate = 1.0
                elif args.score_mode == "consistency_only":
                    w = compute_progress_only_weights(comb_lift)
                    if w is not None:
                        win_i = int(torch.argmax(w).item())
                        v_gate = 1.0 if float(comb_lift[win_i].item()) > args.lift_gate_min else 0.0
                else:
                    if args.weight_norm_mode == "global_std" and global_scales[0] is not None:
                        std_p, std_l, z_scale = global_scales[0]
                        w = compute_global_std_weights(
                            p_end, comb_lift, std_p=std_p, std_l=std_l, z_scale=z_scale,
                            prog_weight=args.global_prog_weight,
                        )
                    else:
                        w = compute_group_weights(p_end, comb_lift, top_k=args.top_k)
                    if w is not None:
                        win_i = int(torch.argmax(w).item())
                        v_gate = 1.0 if float(comb_lift[win_i].item()) > args.lift_gate_min else 0.0
                if w is not None:
                    sample = cand
                    weights = w.to(device=device, dtype=torch.float32)
                    weights_v = weights
                    break
            if sample is None or weights is None:
                continue

            video_lat = sample["video_latents"].to(device=device, dtype=dtype)  # [G, 48, 3, 24, 20]
            action_lat = sample["action_latents"].to(device=device, dtype=dtype)  # [G, 32, 80]
            g = video_lat.shape[0]
            ff_raw = sample["first_frame_latents"].to(device=device, dtype=dtype)
            ff_lat = ff_raw.repeat(g, 1, 1, 1, 1) if ff_raw.shape[0] == 1 else ff_raw
            seq_len = int(sample["seq_len"])
            ctx_trim = sample["context"].to(device=device, dtype=dtype)
            ctx_full = torch.zeros((1, 512, ctx_trim.shape[-1]), device=device, dtype=dtype)
            ctx_full[:, :seq_len] = ctx_trim
            ctx_full = ctx_full.repeat(g, 1, 1)
            seq_lens = torch.full((g,), seq_len, device=device, dtype=torch.long)
            prop_raw = sample["proprio"].to(device=device, dtype=dtype)
            proprio = prop_raw.repeat(g, 1) if prop_raw.shape[0] == 1 else prop_raw

            t_id = torch.randint(0, num_ts, (1,)).repeat(g)
            v_ts = vb.scheduler.timesteps[t_id].to(device=device, dtype=dtype)
            v_sig = vb.scheduler.sigmas[t_id].to(device=device, dtype=dtype).view(g, 1, 1, 1, 1)
            a_ts = action_scheduler.timesteps[t_id].to(device=device, dtype=dtype)
            a_sig = action_scheduler.sigmas[t_id].to(device=device, dtype=dtype).view(g, 1, 1)
            tw_a = action_scheduler.training_weight(t_id).to(device=device, dtype=torch.float32)
            tw_v = vb.scheduler.linear_timesteps_weights[t_id].to(device=device, dtype=torch.float32)

            eps_v = torch.randn_like(video_lat)
            noisy_video = (1.0 - v_sig) * video_lat + v_sig * eps_v
            noisy_video[:, :, 0:1] = ff_lat
            target_v = (eps_v - video_lat).float()

            eps_a = torch.randn_like(action_lat)
            noisy_actions = action_scheduler.add_noise(action_lat, eps_a, a_sig)
            target_a = action_scheduler.training_target(action_lat, eps_a).float()

            # 1. Reference / EMA v_old forward
            orig_ab, orig_pe = arch.action_backbone, arch.proprio_encoder
            saved_lora_data = None
            if ema_lora is not None:
                saved_lora_data = [(m.lora_A.data, m.lora_B.data) for _, m in video_lora_modules]
                for (ea, eb), (_, m) in zip(ema_lora, video_lora_modules):
                    m.lora_A.data = ea
                    m.lora_B.data = eb
                set_lora_scale(video_lora_modules, 1.0)
            else:
                set_lora_scale(video_lora_modules, 0.0)
            if cross_kv_mod is not None:
                cross_kv_mod.enabled = False
            if bridge_mod is not None:
                bridge_mod.enabled = False
            if repa_mod is not None:
                repa_mod.enabled = False
            with torch.no_grad():
                arch.action_backbone = ref_action_backbone
                arch.proprio_encoder = ref_proprio_encoder
                v_old_v, v_old_a = run_forward_both(
                    arch,
                    noisy_video=noisy_video,
                    noisy_actions=noisy_actions,
                    video_timesteps=v_ts,
                    action_timesteps=a_ts,
                    first_frame_latents=ff_lat,
                    context=ctx_full,
                    seq_lens=seq_lens,
                    proprio=proprio,
                )
                v_old_v = v_old_v.float()
                v_old_a = v_old_a.float()
                if sft_action_backbone is not None:
                    arch.action_backbone = sft_action_backbone
                    arch.proprio_encoder = sft_proprio_encoder
                    _, v_sft_a = run_forward_both(
                        arch,
                        noisy_video=noisy_video,
                        noisy_actions=noisy_actions,
                        video_timesteps=v_ts,
                        action_timesteps=a_ts,
                        first_frame_latents=ff_lat,
                        context=ctx_full,
                        seq_lens=seq_lens,
                        proprio=proprio,
                    )
                    v_sft_a = v_sft_a.float()
                else:
                    v_sft_a = v_old_a
            arch.action_backbone, arch.proprio_encoder = orig_ab, orig_pe
            if saved_lora_data is not None:
                for (sa, sb), (_, m) in zip(saved_lora_data, video_lora_modules):
                    m.lora_A.data = sa
                    m.lora_B.data = sb
            set_lora_scale(video_lora_modules, 1.0)
            if cross_kv_mod is not None:
                cross_kv_mod.enabled = True
            if bridge_mod is not None:
                bridge_mod.enabled = True
            if repa_mod is not None:
                repa_mod.clear()
                repa_mod.enabled = True

            # 2. Trainable joint forward (Video LoRA + ActionDiT)
            v_th_v, v_th_a = run_forward_both(
                arch,
                noisy_video=noisy_video,
                noisy_actions=noisy_actions,
                video_timesteps=v_ts,
                action_timesteps=a_ts,
                first_frame_latents=ff_lat,
                context=ctx_full,
                seq_lens=seq_lens,
                proprio=proprio,
            )
            v_th_v = v_th_v.float()
            v_th_a = v_th_a.float()

            # Action NFT loss on EEF20
            vt_a = v_th_a.index_select(-1, eef_idx_t)
            vo_a = v_old_a.index_select(-1, eef_idx_t)
            u_a = target_a.index_select(-1, eef_idx_t)

            v_pos_a = (1.0 - args.beta_action) * vo_a + args.beta_action * vt_a
            v_neg_a = (1.0 + args.beta_action) * vo_a - args.beta_action * vt_a
            if args.per_trans_alpha > 0.0 and "aidc_per_trans_lift" in sample:
                pt_lift = sample["aidc_per_trans_lift"].to(device=device, dtype=torch.float32)  # [G, 8]
                z_m = (pt_lift - pt_lift.mean(dim=0, keepdim=True)) / (pt_lift.std(dim=0, unbiased=False, keepdim=True) + 1e-5)
                w_seg = ((1.0 - args.per_trans_alpha) * weights.unsqueeze(1) + args.per_trans_alpha * torch.sigmoid(z_m)).clamp(0.0, 1.0)
                w_step = w_seg.repeat_interleave(vt_a.shape[1] // w_seg.shape[1], dim=1)  # [G, 32]
                mse_pos_a_step = (v_pos_a - u_a).square().mean(dim=2)
                mse_neg_a_step = (v_neg_a - u_a).square().mean(dim=2)
                loss_nft_a = ((w_step * mse_pos_a_step + (1.0 - w_step) * mse_neg_a_step).mean(dim=1) * tw_a).mean()
            else:
                mse_pos_a = (v_pos_a - u_a).square().mean(dim=(1, 2))
                mse_neg_a = (v_neg_a - u_a).square().mean(dim=(1, 2))
                if args.use_adaptive_weight:
                    aw_pa = 1.0 / (mse_pos_a.detach().sqrt() + 1e-2)
                    aw_pa = aw_pa / aw_pa.mean().clamp_min(1e-6)
                    aw_na = 1.0 / (mse_neg_a.detach().sqrt() + 1e-2)
                    aw_na = aw_na / aw_na.mean().clamp_min(1e-6)
                    loss_nft_a = ((weights * aw_pa * mse_pos_a + (1.0 - weights) * aw_na * mse_neg_a) * tw_a).mean()
                elif args.asymmetric_loss_gate and "loss_gate_a" in sample:
                    lg_a = sample["loss_gate_a"].to(device=device, dtype=torch.float32)
                    loss_nft_a = (lg_a * (weights * mse_pos_a + (1.0 - weights) * mse_neg_a) * tw_a).mean()
                else:
                    loss_nft_a = ((weights * mse_pos_a + (1.0 - weights) * mse_neg_a) * tw_a).mean()
            vsft_a = v_sft_a.index_select(-1, eef_idx_t)
            mse_anc_a = (vt_a - vsft_a).square().mean(dim=(1, 2))
            loss_anc_a = (mse_anc_a * tw_a).mean()

            # Video NFT loss on future latent frames [:, :, 1:]
            vt_v = v_th_v[:, :, 1:]
            vo_v = v_old_v[:, :, 1:]
            u_v = target_v[:, :, 1:]

            v_pos_v = (1.0 - args.beta_video) * vo_v + args.beta_video * vt_v
            v_neg_v = (1.0 + args.beta_video) * vo_v - args.beta_video * vt_v
            mse_pos_v = (v_pos_v - u_v).square().mean(dim=(1, 2, 3, 4))
            mse_neg_v = (v_neg_v - u_v).square().mean(dim=(1, 2, 3, 4))
            mse_anc_v = (vt_v - vo_v).square().mean(dim=(1, 2, 3, 4))
            if args.use_adaptive_weight:
                aw_pv = 1.0 / (mse_pos_v.detach().sqrt() + 1e-2)
                aw_pv = aw_pv / aw_pv.mean().clamp_min(1e-6)
                aw_nv = 1.0 / (mse_neg_v.detach().sqrt() + 1e-2)
                aw_nv = aw_nv / aw_nv.mean().clamp_min(1e-6)
                loss_nft_v = ((weights_v * aw_pv * mse_pos_v + (1.0 - weights_v) * aw_nv * mse_neg_v) * tw_v).mean()
            else:
                if args.asymmetric_loss_gate and "loss_gate_v" in sample:
                    lg_v = sample["loss_gate_v"].to(device=device, dtype=torch.float32)
                    loss_nft_v = (lg_v * (weights_v * mse_pos_v + (1.0 - weights_v) * mse_neg_v) * tw_v).mean()
                else:
                    loss_nft_v = ((weights_v * mse_pos_v + (1.0 - weights_v) * mse_neg_v) * tw_v).mean()
            loss_anc_v = (mse_anc_v * tw_v).mean()

            depth_w = float(sample.get("depth_weight", 1.0))
            loss_br_rw = torch.tensor(0.0, device=device)
            br_pa_mean = 0.5
            br_acc = 0.5
            br_rw_weight = 0.0
            sigma_scalar = float(a_sig[0].item())
            if bridge_mod is not None and args.lambda_bridge_rw > 0.0 and "route_target_a_wins" in sample:
                tgt_pa = sample["route_target_a_wins"].to(device=device, dtype=torch.float32)
                raw_br_rw, br_pa_mean, br_acc = bridge_mod.compute_rw_loss(tgt_pa)
                if sigma_scalar <= args.bridge_rw_sigma_max:
                    br_rw_weight = (max(0.0, 1.0 - sigma_scalar) ** args.bridge_rw_low_noise_power) if args.bridge_rw_low_noise_power > 0.0 else 1.0
                    loss_br_rw = raw_br_rw * br_rw_weight
                if sigma_scalar <= 0.35:
                    step_br_low_rw += float(raw_br_rw.item())
                    step_br_low_acc += br_acc
                    step_br_low_n += 1
                else:
                    step_br_high_acc += br_acc
                    step_br_high_n += 1
                step_br_rw += float(raw_br_rw.item())
                step_br_pa += br_pa_mean
                step_br_acc += br_acc
            loss_repa_a = torch.tensor(0.0, device=device)
            loss_repa_v = torch.tensor(0.0, device=device)
            if repa_mod is not None and repa_teacher is not None and "route_target_a_wins" in sample:
                tgt_pa = sample["route_target_a_wins"].to(device=device, dtype=torch.float32)
                tgt_pv = 1.0 - tgt_pa
                iq, fq = repa_mod.compute_teacher_targets(repa_teacher, video_lat, action_lat[:, :32, eef_idx_t])
                loss_repa_a, loss_repa_v, cos_a, cos_v = repa_mod.compute_loss(iq, fq, p_v=tgt_pv, p_a=tgt_pa)
                step_repa_cos_a += cos_a
                step_repa_cos_v += cos_v
            total_loss = depth_w * (
                loss_nft_a
                + args.lambda_anchor_action * loss_anc_a
                + args.video_loss_weight * (v_gate * loss_nft_v + args.lambda_anchor_video * loss_anc_v)
                + args.lambda_bridge_rw * loss_br_rw
                + args.lambda_repa_a * loss_repa_a
                + args.lambda_repa_v * loss_repa_v
            )
            (total_loss / args.grad_accum).backward()

            step_loss += float(total_loss.item())
            step_nft_a += float(loss_nft_a.item())
            step_nft_v += float(loss_nft_v.item())
            step_anc_a += float(loss_anc_a.item())
            step_anc_v += float(loss_anc_v.item())
            step_vgate += v_gate
            valid_accum += 1

        if valid_accum == 0:
            continue

        if distributed:
            for param in trainable_params:
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
        optimizer.step()

        if args.ema_decay > 0.0:
            d_ema = args.ema_decay
            with torch.no_grad():
                for p_ref, p_cur in zip(ref_action_backbone.parameters(), arch.action_backbone.parameters()):
                    p_ref.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)
                if ref_proprio_encoder is not None:
                    for p_ref, p_cur in zip(ref_proprio_encoder.parameters(), arch.proprio_encoder.parameters()):
                        p_ref.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)
                if ema_lora is not None:
                    for (ea, eb), (_, m) in zip(ema_lora, video_lora_modules):
                        ea.mul_(d_ema).add_(m.lora_A.data, alpha=1.0 - d_ema)
                        eb.mul_(d_ema).add_(m.lora_B.data, alpha=1.0 - d_ema)

        if rank == 0 and (step % args.log_every == 0 or step == 1 or step == args.steps):
            rec = {
                "step": step,
                "lr_a": round(optimizer.param_groups[0]["lr"], 8),
                "lr_v": round(optimizer.param_groups[1]["lr"], 8),
                "loss": round(step_loss / valid_accum, 5),
                "nft_a": round(step_nft_a / valid_accum, 5),
                "nft_v": round(step_nft_v / valid_accum, 5),
                "anc_a": round(step_anc_a / valid_accum, 6),
                "anc_v": round(step_anc_v / valid_accum, 6),
                "v_gate": round(step_vgate / valid_accum, 3),
                "grad_norm": round(grad_norm, 4),
                "elapsed_s": round(time.monotonic() - t_start, 1),
            }
            if cross_kv_mod is not None:
                rec["ckv"] = cross_kv_mod.stats()
            if bridge_mod is not None:
                rec["br_rw"] = round(step_br_rw / valid_accum, 4)
                rec["br_pa"] = round(step_br_pa / valid_accum, 4)
                rec["br_acc"] = round(step_br_acc / valid_accum, 4)
                if step_br_low_n > 0:
                    rec["br_low_rw"] = round(step_br_low_rw / step_br_low_n, 4)
                    rec["br_low_acc"] = round(step_br_low_acc / step_br_low_n, 4)
                if step_br_high_n > 0:
                    rec["br_high_acc"] = round(step_br_high_acc / step_br_high_n, 4)
                rec["br"] = bridge_mod.stats()
            if repa_mod is not None:
                rec["repa_cos_a"] = round(step_repa_cos_a / valid_accum, 4)
                rec["repa_cos_v"] = round(step_repa_cos_v / valid_accum, 4)
            metrics_history.append(rec)
            print(f"[joint-nft][{args.score_mode}] {json.dumps(rec)}", flush=True)

    if distributed:
        dist.barrier()

    if rank == 0:
        out_dir = Path(args.out_ckpt_dir)
        save_action_delta_checkpoint(out_dir, arch)
        save_video_lora_checkpoint(out_dir, video_lora_modules, rank=args.lora_rank, alpha=args.lora_alpha)
        if cross_kv_mod is not None:
            from decoupled_cross_kv import save_decoupled_cross_kv

            save_decoupled_cross_kv(out_dir, cross_kv_mod)
        if bridge_mod is not None:
            from bridge_expert_mot import save_bridge_expert

            save_bridge_expert(out_dir, bridge_mod)
        (out_dir / "train_metrics.json").write_text(
            json.dumps({"args": vars(args), "history": metrics_history}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[joint-nft][{args.score_mode}] Done in {time.monotonic() - t_start:.1f}s -> {out_dir}", flush=True)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
