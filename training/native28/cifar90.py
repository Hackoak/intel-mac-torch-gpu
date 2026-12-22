"""P2.4: validation-selected native CUDA training on CIFAR-10."""

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale
from capacity import sample

SEED = 284
BATCH = 256


def network():
    layers = [nn.Conv2d(3, 24, 2, bias=False), nn.GELU()]
    layers[0].weight.requires_grad_(False)
    channels = 24
    for width in (64, 192, 256):
        layers.extend(
            [
                scale.b.conv(channels, width),
                nn.MaxPool2d(2),
                nn.BatchNorm2d(width),
                nn.GELU(),
                scale.b.conv(width, width),
                nn.BatchNorm2d(width),
                nn.GELU(),
            ]
        )
        channels = width
    return nn.Sequential(
        nn.ZeroPad2d((0, 1, 0, 1)),
        *layers,
        nn.MaxPool2d(4),
        nn.Flatten(),
        nn.Linear(256, 10),
    )


@torch.no_grad()
def whiten(net, x):
    patches = F.pixel_unshuffle(x[:4096].cpu(), 2).permute(0, 2, 3, 1).reshape(-1, 12)
    values, basis = torch.linalg.eigh(patches.T @ patches / len(patches))
    filters = (basis.T / (values[:, None] + 0.005).sqrt()).reshape(12, 3, 2, 2)
    net[1].weight.copy_(torch.cat([filters, -filters]))


def split(data):
    x, y = data
    rng = torch.Generator().manual_seed(SEED)
    labels = y.cpu()
    groups = [
        torch.where(labels == k)[0][torch.randperm(5000, generator=rng)]
        for k in range(10)
    ]
    train = torch.cat([g[200:] for g in groups])
    val = torch.cat([g[:200] for g in groups])
    assert torch.cat((train, val)).unique().numel() == 50000

    def select(indices):
        idx = indices.cuda()
        return x.index_select(0, idx), y.index_select(0, idx)

    return select(train), select(val)


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat([net(part).cpu() for part in x.split(BATCH)])


def accuracy(logits, labels):
    assert torch.isfinite(logits).all()
    return int((logits.argmax(1) == labels.cpu()).sum()) / len(labels)


def cooling():
    start = time.monotonic()
    temp, used = sample()
    if temp >= 71:
        print("Cooling", temp, flush=True)
        while sample()[0] > 58:
            if time.monotonic() - start > 120:
                raise TimeoutError("GPU cooldown timed out")
            time.sleep(3)
    return temp, used


@torch.no_grad()
def update(ema, net, decay):
    for target, source in zip(ema.state_dict().values(), net.state_dict().values()):
        if target.is_floating_point():
            target.lerp_(source, 1 - decay)
        else:
            target.copy_(source)


def train(out, epochs):
    (x, y), (vx, vy) = split(scale.b.cifar()[0])
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    net = network()
    whiten(net, x[:, :, 4:36, 4:36])
    net.cuda()
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=0.003,
        weight_decay=0.08,
        foreach=False,
    )
    history = []
    latest = out / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        assert saved["epochs"] == epochs
        net.load_state_dict(saved["net"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        history = saved["history"]
        del saved
    axis = torch.arange(32, device="cuda")
    print(
        torch.__version__,
        torch.cuda.get_device_name(),
        sum(p.numel() for p in net.parameters()),
        len(x),
        len(vx),
        flush=True,
    )
    batches = math.ceil(len(x) / BATCH)
    for epoch in range(len(history), epochs):
        start = time.monotonic()
        net.train()
        rng = torch.Generator().manual_seed(SEED + epoch + 1)
        order = torch.randperm(len(x), generator=rng).cuda()
        offsets = torch.randint(9, (len(x), 3), generator=rng)
        offsets[:, 2] = torch.randint(2, (len(x),), generator=rng)
        centers = torch.randint(32, (len(x), 2), generator=rng)
        aug = torch.cat([offsets, centers], 1).cuda()
        losses = []
        telemetry = []
        torch.cuda.reset_peak_memory_stats()
        for i, (idx, params) in enumerate(zip(order.split(BATCH), aug.split(BATCH))):
            if i % 10 == 0:
                telemetry.append(cooling())
            step = epoch * batches + i
            progress = step / (epochs * batches)
            lr = 0.003 * (
                0.1 + 0.9 * progress / 0.1
                if progress < 0.1
                else 0.01 + 0.99 * math.cos(math.pi * (progress - 0.1) / 1.8) ** 2
            )
            opt.param_groups[0]["lr"] = lr
            images = scale.augment(x.index_select(0, idx), params[:, :3])
            if progress < 0.92:
                row = (axis - params[:, 3, None]).abs() <= 5
                col = (axis - params[:, 4, None]).abs() <= 5
                images.masked_fill_((row[:, :, None] & col[:, None, :])[:, None], 0.0)
            labels = y.index_select(0, idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = net(images)
                loss = F.cross_entropy(scores, labels, label_smoothing=0.1)
            assert scores.dtype == torch.bfloat16
            loss.backward()
            opt.step()
            if (i + 1) % 4 == 0 or i + 1 == batches:
                update(ema, net, min(0.95, step / (step + 10)))
            losses.append(loss.detach() * len(idx))
            if i in (0, 49, 99, 149):
                print(
                    epoch + 1,
                    i + 1,
                    round(loss.item(), 4),
                    round(time.monotonic() - start, 1),
                    telemetry[-1],
                    flush=True,
                )
        torch.cuda.synchronize()
        train_seconds = time.monotonic() - start
        mean_loss = torch.stack(losses).sum().item() / len(x)
        assert math.isfinite(mean_loss)
        assert all(
            int(s["step"].item()) == (epoch + 1) * batches for s in opt.state.values()
        )
        telemetry.append(cooling())
        scores = predict(ema, vx)
        acc = accuracy(scores, vy)
        val_loss = F.cross_entropy(scores, vy.cpu()).item()
        best = max([r["validation"] for r in history], default=-1)
        record = {
            "epoch": epoch + 1,
            "loss": mean_loss,
            "validation": acc,
            "val_loss": val_loss,
            "seconds": train_seconds,
            "lr": lr,
            "temp_c": max(t[0] for t in telemetry),
            "device_mib": max(t[1] for t in telemetry),
            "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        history.append(record)
        if acc > best:
            scale.save(
                {"model": ema.state_dict(), "epoch": epoch + 1, "validation": acc},
                out / "best.pt",
            )
        scale.save(
            {
                "net": net.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "epochs": epochs,
                "history": history,
            },
            latest,
        )
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.__version__.startswith("2.8.")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(exist_ok=True, parents=True)
    train(args.output, args.epochs)
