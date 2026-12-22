"""P2.3. Probe one batch in an isolated CUDA process."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memory as m


class ChunkedEmbedding(torch.nn.Module):
    """Bound each embedding backward kernel to 2048 IDs on TinyGPU."""

    def __init__(self, emb):
        super().__init__()
        self.emb = emb

    def forward(self, ids):
        return torch.cat([self.emb(part) for part in ids.split(8)])


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tinygpu_smi.backend import Monitor


def sample():
    card = Monitor().sample(metadata=False, processes=False)[0]
    return float(card["gpu_temp_c"]), float(card["vram_used_mib"])


def cool():
    start = time.monotonic()
    while True:
        temp, _ = sample()
        if temp <= 60:
            return
        if time.monotonic() - start > 100:
            raise TimeoutError("GPU still above 60 C after cooldown")
        time.sleep(3)


def probe(name, mode, size, steps, output):
    torch.set_num_threads(2)
    torch.manual_seed(m.b.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.is_available() and torch.__version__.startswith("2.8.")
    free, total = torch.cuda.mem_get_info()
    depth, width, heads, context, _ = m.CONFIG[name]
    row = {
        "name": name,
        "mode": mode,
        "batch": size,
        "steps": steps,
        "context": context,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "free_mib": free / m.MIB,
        "total_mib": total / m.MIB,
        "records": [],
    }
    print(name, mode, size, steps, row["free_mib"], flush=True)
    net = m.Decoder(*m.CONFIG[name]).train()
    net.emb = ChunkedEmbedding(net.emb)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=32.0)
    m.b.CONFIG[name] = (depth, width, heads, context, size)
    batch, *_ = m.b.data(name, steps)

    def save():
        p = output / f"{name}-{mode}-{size}-{steps}.json"
        p.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")

    try:
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            cool()
            start = time.perf_counter()
            phase = "forward"
            x, y = batch(i)
            with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                logits = net(x, mode == "checkpoint")
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            assert logits.dtype == torch.float16
            phase = "backward"
            scaler.scale(loss).backward()
            torch.cuda.synchronize()
            phase = "AdamW"
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            assert math.isfinite(loss.item()) and scaler.get_scale() == 32
            rec = {
                "step": i + 1,
                "loss": loss.item(),
                "seconds": elapsed,
                "allocated_mib": torch.cuda.max_memory_allocated() / m.MIB,
                "reserved_mib": torch.cuda.max_memory_reserved() / m.MIB,
            }
            rec["temperature_c"], rec["device_used_mib"] = sample()
            row["records"].append(rec)
            print(rec, flush=True)
            del x, y, loss, logits
        assert len(opt.state) == len(list(net.parameters()))
        assert all(int(s["step"].item()) == steps for s in opt.state.values())
        row.update(
            status="pass",
            rate=context
            * size
            * (steps - 1)
            / sum(t["seconds"] for t in row["records"][1:]),
        )
    except torch.cuda.OutOfMemoryError as exc:
        row.update(
            status="oom",
            phase=phase,
            error=str(exc).split(" Of the allocated")[0][:320],
        )
    except RuntimeError as exc:
        row.update(status="error", phase=phase, error=str(exc)[:320])
    row.update(
        peak_mib=max(
            [torch.cuda.max_memory_allocated() / m.MIB]
            + [t["allocated_mib"] for t in row["records"]]
        ),
        reserved_mib=max(
            [torch.cuda.max_memory_reserved() / m.MIB]
            + [t["reserved_mib"] for t in row["records"]]
        ),
    )
    save()
    print(row["status"], row.get("error", ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=m.CONFIG)
    p.add_argument("mode", choices=["ordinary", "checkpoint"])
    p.add_argument("size", type=int)
    p.add_argument("steps", type=int)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assert a.size > 0 and a.steps >= 2
    a.output.mkdir(exist_ok=True, parents=True)
    probe(a.name, a.mode, a.size, a.steps, a.output)
