"""Measure activation checkpointing on two large causal decoders."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as b

CONFIG = {"250m": (20, 1024, 16, 256, 8), "350m": (28, 1024, 16, 256, 8)}
MIB = 2**20


class Decoder(nn.Module):
    def __init__(self, depth, width, heads, context, batch):
        super().__init__()
        # Transfer each block immediately to bound host memory.
        self.emb = nn.Embedding(b.lm.V, width).cuda()
        self.position = nn.Parameter((torch.randn(context, width) * 0.02).cuda())
        self.blocks = nn.ModuleList(b.Block(width, heads).cuda() for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, b.lm.V)).cuda()

    def forward(self, x, recompute=False):
        h = self.emb(x) + self.position[: x.size(1)]
        for i, block in enumerate(self.blocks, 1):
            if recompute:
                # No stochastic layers. Inputs already require gradients.
                h = checkpoint(block, h, use_reentrant=True, preserve_rng_state=False)
            else:
                h = block(h)
            if i % 4 == 0:
                torch.cuda.synchronize()
                if h.requires_grad:
                    h.register_hook(sync_backward)
        return self.head(h)


def sync_backward(grad):
    torch.cuda.synchronize()
    return grad


def shards(net):
    yield (
        "input",
        {"position": net.position.detach(), "embedding": net.emb.weight.detach()},
    )
    for i, layer in enumerate(net.blocks):
        yield f"block-{i:02}", layer.state_dict()
    yield "head", net.head.state_dict()


def export(net, folder, verify=False):
    folder.mkdir(exist_ok=True)
    for name, state in shards(net):
        path = folder / f"{name}.pt"
        if verify:
            saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            assert saved.keys() == state.keys()
            for k, v in state.items():
                torch.testing.assert_close(v.cpu(), saved[k], rtol=0, atol=0)
            continue
        tmp = path.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in state.items()}, tmp)
        saved = torch.load(tmp, weights_only=True, map_location="cpu", mmap=True)
        assert saved.keys() == state.keys()
        for k, value in state.items():
            assert torch.equal(value.cpu(), saved[k]) and torch.isfinite(saved[k]).all()
        del saved
        tmp.replace(path)


@torch.no_grad()
def evaluate(net, x, y):
    net.eval()
    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        scores = torch.cat([net(part).float().cpu() for part in x.split(8)])
    loss = F.cross_entropy(scores.flatten(0, 1), y.flatten().cpu()).item()
    assert math.isfinite(loss)
    return {"loss": loss, "perplexity": math.exp(loss), "targets": y.numel()}


def run(name, mode, out):
    assert torch.cuda.is_available() and torch.__version__.startswith("2.8.")
    torch.set_num_threads(2)
    torch.manual_seed(b.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    b.CONFIG.update(CONFIG)
    batch, xv, yv, _, _, order = b.data(name, 100)
    net = Decoder(*CONFIG[name])
    count = sum(p.numel() for p in net.parameters())
    print(name, mode, count, "parameters")
    initial = evaluate(net, xv, yv)
    print("initial", initial)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=32.0)
    use_cp = mode == "checkpoint"
    steps = 100
    records = []
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        x, y = batch(i)
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            logits = net(x, use_cp)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        assert logits.dtype == torch.float16
        forward = torch.cuda.max_memory_allocated() / MIB
        scaler.scale(loss).backward()
        backward = torch.cuda.max_memory_allocated() / MIB
        if i == 0:
            assert all(p.grad is not None and p.grad.is_cuda for p in net.parameters())
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / MIB
        loss_value = loss.item()
        assert math.isfinite(loss_value)
        records.append(
            {
                "step": i + 1,
                "loss": loss_value,
                "seconds": elapsed,
                "forward_mib": forward,
                "backward_mib": backward,
                "peak_mib": peak,
            }
        )
        if i < 2 or (i + 1) % 10 == 0:
            print(records[-1])
        del logits, loss
    assert len(opt.state) == len(list(net.parameters()))
    assert all(int(s["step"].item()) == steps for s in opt.state.values())
    opt.zero_grad(set_to_none=True)
    del opt, scaler
    torch.cuda.empty_cache()
    final = evaluate(net, xv, yv)
    assert final["loss"] < initial["loss"]
    if use_cp:
        export(net, out / name)
    elif (out / name / "head.pt").exists():
        export(net, out / name, verify=True)
        print("All ordinary weights match saved checkpointed weights")
    row = {
        "name": name,
        "mode": mode,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "parameters": count,
        "config": CONFIG[name],
        "seed": b.SEED,
        "steps": steps,
        "initial": initial,
        "final": final,
        "records": records,
        "schedule": hashlib.sha256(order.numpy().tobytes()).hexdigest(),
        "rate": 2048 * (steps - 2) / sum(r["seconds"] for r in records[2:]),
    }
    (out / f"{name}-{mode}.json").write_text(
        json.dumps(row, indent=2, allow_nan=False) + "\n"
    )
    print("PASS", name, mode, row["rate"], final)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=CONFIG)
    p.add_argument("mode", choices=["ordinary", "checkpoint"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.name, args.mode, args.output)
