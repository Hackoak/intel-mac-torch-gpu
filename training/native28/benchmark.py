"""Native PyTorch 2.8 training on the LocalLLM Intel Mac. Run one case per process."""

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import language_model as lm
from cnn.fetch import PATH, verify

SEED = 281
PRECISION = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
CONFIG = {"small": (4, 256, 4, 128, 16), "large": (6, 384, 6, 256, 8)}


def conv(a, b, stride=1):
    return nn.Conv2d(a, b, 3, stride, 1, bias=False)


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        stride = 1 if a == b else 2
        self.body = nn.Sequential(
            conv(a, b, stride),
            nn.BatchNorm2d(b),
            nn.ReLU(),
            conv(b, b),
            nn.BatchNorm2d(b),
        )
        self.skip = (
            nn.Identity()
            if a == b
            else nn.Sequential(
                nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b)
            )
        )

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


def resnet20():
    layers = [conv(3, 16), nn.BatchNorm2d(16), nn.ReLU()]
    channels = 16
    for width in (16, 32, 64):
        for _ in range(3):
            layers.append(Residual(channels, width))
            channels = width
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10)
    )


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        b, t, d = x.shape
        parts = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = parts.permute(2, 0, 3, 1, 4).unbind()
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self, depth, width, heads, context, batch):
        super().__init__()
        self.emb = nn.Embedding(lm.V, width)
        self.position = nn.Parameter(torch.randn(context, width) * 0.02)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(depth)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, lm.V))

    def forward(self, x):
        return self.head(self.blocks(self.emb(x) + self.position[: x.shape[1]]))


def build(case):
    return resnet20() if case == "resnet20" else Decoder(*CONFIG[case])


def cifar():
    verify(PATH)
    with tarfile.open(PATH) as archive:

        def read(name):
            with archive.extractfile(f"cifar-10-batches-bin/{name}.bin") as f:
                return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8).view(
                    10000, 3073
                )

        def split(raw):
            labels = raw[:, 0].long()
            assert labels.min() >= 0 and labels.max() < 10
            # Transfer once. Keep normalized FP32 data resident during timing.
            x = raw[:, 1:].contiguous().reshape(-1, 3, 32, 32).cuda().float().div_(255)
            x.sub_(
                torch.tensor([0.4914, 0.4822, 0.4465], device="cuda")[
                    None, :, None, None
                ]
            )
            x.div_(
                torch.tensor([0.247, 0.243, 0.262], device="cuda")[None, :, None, None]
            )
            return x, labels.cuda()

        return split(torch.cat([read(f"data_batch_{i}") for i in range(1, 6)])), split(
            read("test_batch")
        )


def data(case, steps):
    rng = torch.Generator().manual_seed(SEED + 1)
    if case == "resnet20":
        (x, y), (vx, vy) = cifar()
        order = torch.randperm(len(y), generator=rng)
        indices = order.cuda().split(128)

        def batch(i):
            idx = indices[i]
            return x.index_select(0, idx), y.index_select(0, idx)

        return batch, vx, vy, 128, len(indices), order
    _, train, val, _ = lm.corpus()
    context, b = CONFIG[case][-2:]
    order = torch.randint(len(train) - 256, (steps, b, 1), generator=rng)
    windows = (order + torch.arange(context + 1)).cuda()
    ids = train.cuda()

    def batch(i):
        z = ids.index_select(0, windows[i].flatten()).view(b, context + 1)
        return z[:, :-1].contiguous(), z[:, 1:].contiguous()

    n = (len(val) - 1) // 256 * 256
    return (
        batch,
        val[:n].view(-1, context).cuda(),
        val[1 : n + 1].view(-1, context).cuda(),
        b,
        steps,
        order,
    )


@torch.no_grad()
def evaluate(net, x, y, batch):
    net.eval()
    logits = torch.cat([net(part).flatten(end_dim=-2).cpu() for part in x.split(batch)])
    labels = y.flatten().cpu()
    loss = F.cross_entropy(logits, labels).item()
    assert math.isfinite(loss)
    return {
        "loss": loss,
        "accuracy": (logits.argmax(1) == labels).float().mean().item(),
        "count": len(labels),
    }


def run(case, precision, output, steps=200):
    assert (
        torch.__version__.startswith("2.8.")
        and torch.cuda.is_available()
        and "torch_macuda" not in sys.modules
    )
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    vision = case == "resnet20"
    dtype = PRECISION[precision]
    net = build(case)
    sha = hashlib.sha256()
    for p in net.parameters():
        sha.update(p.detach().numpy().tobytes())
    net.cuda()
    if case == "125m":
        # Bound outstanding work on TinyGPU during long FP32 evaluation passes.
        def drain(module, inputs, output):
            if not module.training:
                torch.cuda.synchronize()

        for block in net.blocks[3::4]:
            block.register_forward_hook(drain)
    batch, vx, vy, b, steps, order = data(case, steps)
    assert steps >= 20
    print(
        case,
        precision,
        sum(p.numel() for p in net.parameters()),
        "parameters",
        steps,
        "steps",
        flush=True,
    )
    baseline = evaluate(net, vx, vy, b)
    print("Initial", baseline, flush=True)
    net.train()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001 if vision else 0.0005, foreach=False
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=dtype == torch.float16, init_scale=128.0
    )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    warmup = 10
    windows = []
    total_units = 0
    losses = []
    for i in range(steps):
        if i == warmup or (i > warmup and (i - warmup) % 40 == 0):
            torch.cuda.synchronize()
            t = time.perf_counter()
            units = 0
        x, y = batch(i)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=precision != "fp32"):
            logits = net(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        assert logits.dtype == dtype
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
        if i == 0:
            assert all(
                p.is_cuda and p.grad is not None and p.grad.is_cuda
                for p in net.parameters()
            )
        if i < warmup:
            continue
        units += y.numel()
        if (i + 1 - warmup) % 40 == 0 or i + 1 == steps:
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t
            total_units += units
            windows.append(
                {
                    "end": i + 1,
                    "units": units,
                    "seconds": seconds,
                    "rate": units / seconds,
                }
            )
            print(
                f"{i + 1}/{steps} loss={loss.item():.4f} rate={units / seconds:.1f}",
                flush=True,
            )
    peak = torch.cuda.max_memory_allocated() / 2**20
    assert torch.isfinite(torch.stack(losses).cpu()).all()
    updates = {int(s["step"].item()) for s in opt.state.values()}
    assert updates == {steps}, f"Skipped updates: {updates} vs {steps}"
    assert all(
        p.dtype == torch.float32 and opt.state[p]["exp_avg"].is_cuda
        for p in net.parameters()
    )
    final = evaluate(net, vx, vy, b)
    assert final["loss"] < baseline["loss"] and final["accuracy"] > baseline["accuracy"]
    if not vision:
        for metrics in (baseline, final):
            metrics["perplexity"] = math.exp(metrics["loss"])
    weights = {k: v.cpu() for k, v in net.state_dict().items()}
    path = output / f"{case}-{precision}.pt"
    temp = path.with_suffix(".tmp")
    torch.save(weights, temp)
    restored = build(case)
    restored.load_state_dict(torch.load(temp, map_location="cpu", weights_only=True))
    restored.eval()
    with torch.no_grad():
        cpu = restored(vx[:4].cpu())
        actual = net(vx[:4]).cpu()
        error = (cpu - actual).abs().max().item()
        torch.testing.assert_close(actual, cpu, atol=1e-3, rtol=1e-3)
    os.replace(temp, path)
    elapsed = sum(w["seconds"] for w in windows)
    result = {
        "case": case,
        "precision": precision,
        "seed": SEED,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "parameters": sum(p.numel() for p in net.parameters()),
        "initial_sha256": sha.hexdigest(),
        "schedule_sha256": hashlib.sha256(order.numpy().tobytes()).hexdigest(),
        "batch": b,
        "steps": steps,
        "updates": updates.pop(),
        "warmup": warmup,
        "timed_units": total_units,
        "timed_seconds": elapsed,
        "rate": total_units / elapsed,
        "unit": "images/s" if vision else "tokens/s",
        "peak_allocated_mib": peak,
        "grad_scale": scaler.get_scale(),
        "baseline": baseline,
        "final": final,
        "cpu_reload_max_error": error,
        "windows": windows,
    }
    path.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("PASS", case, precision, final, result["rate"], result["unit"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["resnet20", *CONFIG])
    parser.add_argument("precision", choices=PRECISION)
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Transformer steps. ResNet always runs one epoch.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.case, args.precision, args.output, args.steps)
