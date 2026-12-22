"""Score the P2.4 winner and test actual training without overwriting it."""

import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

native = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(native.parent / "training/native28"))
import cifar90 as c  # noqa: E402


def main():
    assert (Path(torch.__file__).parent / "lib/libtinycudnn.dylib").is_file()
    torch.set_num_threads(2)
    torch.manual_seed(286)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = native / "build/cache/torch28-full/cifar90-jkIgsEgU/best.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    (x, y), (test, labels) = c.scale.b.cifar()
    report = {}
    for enabled in [False, True]:
        model = c.network()
        model.load_state_dict(state["model"])
        model.cuda()
        with torch.backends.cudnn.flags(enabled=enabled, allow_tf32=False):
            c.cooling()
            with (
                torch.no_grad(),
                torch.autograd.profiler.profile(use_kineto=False) as trace,
            ):
                model.eval()(test[:8])
            ops = [e.name for e in trace.function_events]
            for key, num in (
                ("aten::cudnn_convolution", 7),
                ("aten::cudnn_batch_norm", 6),
            ):
                assert ops.count(key) == (num if enabled else 0), (key, ops.count(key))
            torch.cuda.synchronize()
            start = time.monotonic()
            logits = c.predict(model, test)
            acc = c.accuracy(logits, labels)
            print("evaluation", enabled, acc, time.monotonic() - start, flush=True)
            assert acc >= 0.9
            if not enabled:
                reference = logits
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=0.00003, foreach=False)
            losses = []
            c.cooling()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for i in range(10):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(x[i * 128 : (i + 1) * 128])
                    loss = F.cross_entropy(pred, y[i * 128 : (i + 1) * 128])
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            assert torch.isfinite(torch.stack(losses)).all()
            assert all(
                int(opt.state[p]["step"]) == 10
                and p.grad.is_cuda
                and torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.requires_grad
            )
            report[str(enabled)] = {
                "accuracy": acc,
                "agreement": int((reference.argmax(1) == logits.argmax(1)).sum()),
                "max_error": (reference - logits).abs().max().item(),
                "losses": torch.stack(losses).cpu().tolist(),
                "seconds": seconds,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            }
            print("training", enabled, seconds, flush=True)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
