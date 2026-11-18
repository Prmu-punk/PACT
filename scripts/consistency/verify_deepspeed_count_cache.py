"""Four-rank ZeRO-2 check: unchanged updates, unused branches and checkpoint resume."""

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import deepspeed
import torch.distributed as dist

from openwam.train.utils.deepspeed_compat import set_deepspeed_parameter_count_cache


class Model(nn.Module):
    def __init__(self, reentrant):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
        self.never_used = nn.Parameter(torch.ones(16))
        self.reentrant = reentrant

    def forward(self, value, branch):
        value = self.layers[0](value)
        value = checkpoint(lambda x: self.layers[1](x).tanh(), value, use_reentrant=self.reentrant)
        return self.layers[branch](value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    root = [tempfile.mkdtemp(prefix="openwam_zero_count_") if rank == 0 else None]
    dist.broadcast_object_list(root, src=0)
    results = []

    for reentrant in (False, True):
        expected = None
        for variant in ("original", "cached", "resume_cached"):
            set_deepspeed_parameter_count_cache(variant != "original")
            torch.manual_seed(123)
            model = Model(reentrant)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
            cfg = {
                "train_micro_batch_size_per_gpu": 4, "gradient_accumulation_steps": 2,
                "bf16": {"enabled": True}, "zero_optimization": {"stage": 2},
                "gradient_clipping": 1.0, "zero_allow_untested_optimizer": True,
                "steps_per_print": 100000,
            }
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=cfg)
            ckpt_dir = str(Path(root[0]) / str(reentrant))
            first = 0
            if variant == "resume_cached":
                loaded, state = engine.load_checkpoint(ckpt_dir, tag="half")
                assert loaded and state["next_microstep"] == 2
                first = state["next_microstep"]

            states, losses = [], []
            for micro in range(first, 4):
                torch.manual_seed(400 + micro * 17 + rank)
                x = torch.randn(4, 16, device=engine.device, dtype=torch.bfloat16, requires_grad=True)
                target = torch.randn_like(x)
                loss = (engine(x, 2 + micro // 2).float() - target.float()).square().mean()
                engine.backward(loss)
                engine.step()
                losses.append(float(loss.detach()))
                states.append({name: p.detach().cpu().clone() for name, p in engine.module.named_parameters()})
                if variant == "original" and micro == 1:
                    engine.save_checkpoint(ckpt_dir, tag="half", client_state={"next_microstep": 2})

            adam = engine.optimizer.optimizer
            opt_state = [{k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                          for k, v in state.items()} for state in adam.state.values()]
            masters = [p.detach().cpu().clone() for group in adam.param_groups for p in group["params"]]
            if expected is None:
                expected = (states, losses, opt_state, masters)
            else:
                torch.testing.assert_close(states, expected[0][first:], rtol=0, atol=0)
                assert losses == expected[1][first:]
                torch.testing.assert_close(opt_state, expected[2], rtol=0, atol=0)
                torch.testing.assert_close(masters, expected[3], rtol=0, atol=0)
            results.append({"reentrant": reentrant, "variant": variant, "passed": True,
                            "global_steps": engine.global_steps, "losses": losses})
            del engine, model, optimizer, adam, states, losses, opt_state, masters
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()

    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, {"rank": rank, "checks": results})
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"status": "passed", "world_size": dist.get_world_size(),
                                         "ranks": gathered}, indent=2) + "\n")
        shutil.rmtree(root[0])
        print(f"VERIFY_PASSED {args.output}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
