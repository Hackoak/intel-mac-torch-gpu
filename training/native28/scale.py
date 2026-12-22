"""Multi-epoch CIFAR and larger character decoder benchmarks."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as b

STAGES = {"resnet18": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3)}
DECODERS = {
    "30m": (10, 512, 8, 256, 8),
    "60m": (12, 640, 10, 256, 8),
    "125m": (16, 800, 10, 256, 8),
}


def model(name):
    if name == "resnet20":
        return b.resnet20()
    if name in DECODERS:
        return b.Decoder(*DECODERS[name])
    layers = [b.conv(3, 64, 2), nn.BatchNorm2d(64), nn.ReLU()]
    channels = 64
    for width, count in zip((64, 128, 256, 512), STAGES[name]):
        for _ in range(count):
            layers.append(b.Residual(channels, width))
            channels = width
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 10)
    )


def augment(images, offsets):
    # One independent horizontal flip and padded crop per example.
    y, x, flip = offsets.unbind(1)
    axis = torch.arange(32, device=images.device)
    rows = y[:, None] + axis
    cols = x[:, None] + torch.where(flip[:, None].bool(), 31 - axis, axis)
    idx = (rows[:, :, None] * 40 + cols[:, None, :]).view(-1, 1, 1024)
    return images.flatten(2).gather(2, idx.expand(-1, 3, -1)).reshape(-1, 3, 32, 32)


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(name, folder, epochs):
    net = model(name).cuda()
    (images, labels), (vx, vy) = b.cifar()
    images = F.pad(images, (4, 4, 4, 4), mode="reflect")
    size = 128
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, foreach=False)
    ckpt = folder / f"{name}.pt"
    history = []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["epochs"] == epochs
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
    params = sum(p.numel() for p in net.parameters())
    print(name, params, flush=True)
    for epoch in range(len(history), epochs):
        rng = torch.Generator().manual_seed(b.SEED + epoch + 1)
        order = torch.randperm(len(labels), generator=rng).cuda()
        offsets = torch.randint(9, (len(labels), 3), generator=rng)
        offsets[:, 2] = torch.randint(2, (len(labels),), generator=rng)
        offsets = offsets.cuda()
        lr = 0.001 * (
            0.1 + 0.9 * math.cos(math.pi * epoch / (2 * max(epochs - 1, 1))) ** 2
        )
        opt.param_groups[0]["lr"] = lr
        net.train()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        losses = []
        for i, (idx, off) in enumerate(zip(order.split(size), offsets.split(size))):
            x = augment(images.index_select(0, idx), off)
            y = labels.index_select(0, idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x)
                loss = F.cross_entropy(logits, y)
            assert logits.dtype == torch.bfloat16
            loss.backward()
            opt.step()
            losses.append(loss.detach() * len(idx))
            if i in (0, 19) or (i + 1) % 100 == 0:
                print(
                    epoch + 1,
                    i + 1,
                    loss.item(),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        avg = torch.stack(losses).sum().item() / len(labels)
        assert math.isfinite(avg)
        assert all(
            int(s["step"].item()) == (epoch + 1) * len(losses)
            for s in opt.state.values()
        )
        history.append(
            {
                "epoch": epoch + 1,
                "lr": lr,
                "loss": avg,
                "seconds": seconds,
                "images_per_second": len(labels) / seconds,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            }
        )
        print(history[-1], flush=True)
        save(
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "epochs": epochs,
                "history": history,
            },
            ckpt,
        )
    net.load_state_dict(
        torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
    )
    metrics = b.evaluate(net, vx, vy, size)
    assert metrics["count"] == 10000 and metrics["accuracy"] > 0.1
    result = {
        "name": name,
        "parameters": params,
        "precision": "bf16",
        "batch": size,
        "history": history,
        "test": metrics,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    (folder / f"{name}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("PASS", name, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["resnet20", *STAGES, *DECODERS])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    assert torch.__version__.startswith("2.8.") and torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(b.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(exist_ok=True, parents=True)
    if args.name in DECODERS:
        b.CONFIG.update(DECODERS)
        b.run(args.name, "fp16", args.output, args.steps)
    else:
        train(args.name, args.output, args.epochs)
