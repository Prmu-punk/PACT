import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from openwam.train.utils.ema import EMA


def check_ema(rank, world_size, path):
    if world_size > 1:
        dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world_size)
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)).to(torch.bfloat16)
    model[0].bias.requires_grad_(False)
    frozen = model[0].bias.detach().clone()
    reference = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
    ema = EMA(model, .999)
    for _ in range(4):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.add_(.125)
                    reference[name] = reference[name] * .999 + param.float() * .001
        ema.update()
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    with ema.apply():
        for name, param in model.named_parameters():
            expected = reference[name].to(param.dtype) if param.requires_grad else frozen
            torch.testing.assert_close(param, expected, rtol=0, atol=0)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param, original[name], rtol=0, atol=0)
    for name, value in ema.shadow.items():
        assert value.dtype == torch.float32
        torch.testing.assert_close(value, reference[name])
    if world_size > 1:
        assert len(ema.shadow) < len(reference)
        dist.destroy_process_group()


def test_ema(tmp_path):
    check_ema(0, 1, tmp_path / "single")


def test_ema_distributed(tmp_path):
    mp.spawn(check_ema, args=(2, tmp_path / "rendezvous"), nprocs=2, join=True)
