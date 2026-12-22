"""Exercise GPU CTC loss and checkpointable dropout against PyTorch references."""

import ctypes as ct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_extended import BAD, check, close, ints, ptr, ref, size  # noqa: E402


def run():
    torch.manual_seed(287)
    torch.set_num_threads(2)
    with torch.cuda.stream(torch.cuda.Stream()), ExitStack() as stack:

        def new(kind=""):
            p = ct.c_void_p()
            check("Create" + kind, ref(p))
            stack.callback(check, "Destroy" + kind, p)
            return p

        h = new()
        check("SetStream", h, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
        x = new("TensorDescriptor")

        def desc(t):
            check("SetTensorNdDescriptor", x, 0, 3, ints(*t.shape), ints(*t.stride()))

        d = new("CTCLossDescriptor")
        check("SetCTCLossDescriptor", d, 0)
        check("SetCTCLossDescriptorEx", d, 0, 1, 1)
        check("SetCTCLossDescriptor_v8", d, 0, 1, 1, 6)
        check("SetCTCLossDescriptor_v9", d, 0, 1, 0, 6)
        logits = torch.randn(9, 4, 7, requires_grad=True)
        labels = [2, 2, 3, 1, 4, 4, 1, 6]
        lengths = [3, 2, 0, 3]
        inputs = [9, 6, 3, 5]
        refcost = F.ctc_loss(
            logits.log_softmax(2),
            torch.tensor(labels),
            inputs,
            lengths,
            reduction="none",
        )
        refcost.sum().backward()
        data = logits.detach().cuda()
        desc(data)
        costs = torch.empty(4, device="cuda")
        grad = torch.empty_like(data)
        meta = [ints(*v) for v in (labels, lengths, inputs)]
        gpu = [
            torch.tensor(v, dtype=torch.int32, device="cuda")
            for v in (labels, lengths, inputs)
        ]
        for device in [False, True]:
            n = size()
            if device:
                check("GetCTCLossWorkspaceSize_v8", h, 0, d, x, x, ref(n))
            else:
                check("GetCTCLossWorkspaceSize", h, x, x, *meta, 0, d, ref(n))
            ws = torch.empty(n.value, dtype=torch.uint8, device="cuda")
            grad.fill_(float("nan"))
            costs.fill_(float("nan"))
            if device:
                check(
                    "CTCLoss_v8",
                    h,
                    0,
                    d,
                    x,
                    ptr(data),
                    *map(ptr, gpu),
                    ptr(costs),
                    x,
                    ptr(grad),
                    n,
                    ptr(ws),
                )
            else:
                args = (h, x, ptr(data), *meta, ptr(costs), x, ptr(grad), 0, d, ptr(ws))
                check("CTCLoss", *args, size(n.value - 1), expected=BAD)
                check("CTCLoss", *args, n)
            close(costs, refcost)
            close(grad, logits.grad)
        print("CTC host and device metadata checks passed")

        src = torch.randn(12, 8, 32, device="cuda")
        desc(src)
        n = size()
        check("DropoutGetStatesSize", h, ref(n))
        state = torch.empty(n.value, dtype=torch.uint8, device="cuda")
        d = new("DropoutDescriptor")
        p = ct.c_float(0.25)
        check("SetDropoutDescriptor", d, h, p, ptr(state), n, ct.c_ulonglong(43))
        m = size()
        check("DropoutGetReserveSpaceSize", x, ref(m))
        mask = torch.empty(m.value, dtype=torch.uint8, device="cuda")

        def forward():
            out = torch.empty_like(src)
            check("DropoutForward", h, d, x, ptr(src), x, ptr(out), ptr(mask), m)
            return out

        first = forward()
        keep = mask.view_as(src).float().cpu()
        assert 0.7 < keep.mean() < 0.8
        close(first, src.cpu() * keep / 0.75)
        grad = torch.randn_like(src)
        dx = torch.empty_like(src)
        check("DropoutBackward", h, d, x, ptr(grad), x, ptr(dx), ptr(mask), m)
        close(dx, grad.cpu() * keep / 0.75)
        saved = state.clone()
        second = forward()
        assert not torch.equal(first.cpu(), second.cpu())
        d = new("DropoutDescriptor")
        check("RestoreDropoutDescriptor", d, h, p, ptr(saved), n, ct.c_ulonglong(0))
        assert torch.equal(second.cpu(), forward().cpu())
        check(
            "SetDropoutDescriptor",
            d,
            h,
            ct.c_float(0),
            None,
            size(0),
            ct.c_ulonglong(0),
        )
        close(forward(), src.cpu())
        torch.cuda.synchronize()
        print("Dropout gradient and checkpoint replay passed")


if __name__ == "__main__":
    run()
