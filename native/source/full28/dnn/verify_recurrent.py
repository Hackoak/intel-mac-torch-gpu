"""Verify each supported recurrent cell against CPU PyTorch autograd."""

import ctypes as ct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_extended import UNSUPPORTED, check, close, ints, ptr, ref, size  # noqa: E402


def run(mode):
    T, B, width_in, H = 6, 3, 5, 7
    net = [
        torch.nn.RNN(width_in, H, nonlinearity="relu"),
        torch.nn.RNN(width_in, H),
        torch.nn.LSTM(width_in, H),
        torch.nn.GRU(width_in, H),
    ][mode]
    with torch.cuda.stream(torch.cuda.Stream()), ExitStack() as stack:

        def new(kind=""):
            p = ct.c_void_p()
            check("Create" + kind, ref(p))
            stack.callback(check, "Destroy" + kind, p)
            return p

        h = new()
        check("SetStream", h, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
        r = new("RNNDescriptor")
        check(
            "SetRNNDescriptor_v8",
            r,
            0,
            mode,
            1,  # single input bias: an accepted limit
            0,
            0,
            0,
            0,
            0,
            width_in,
            H,
            H,
            1,
            None,
            1,
            expected=UNSUPPORTED,
        )
        check(
            "SetRNNDescriptor_v8",
            r,
            0,
            mode,
            2,
            0,
            0,
            0,
            0,
            0,
            width_in,
            H,
            H,
            1,
            None,
            1,
        )
        x, y = new("RNNDataDescriptor"), new("RNNDataDescriptor")
        for desc, width in [(x, width_in), (y, H)]:
            check(
                "SetRNNDataDescriptor", desc, 0, 0, T, B, width, ints(*([T] * B)), None
            )
        hd = new("TensorDescriptor")
        check("SetTensorNdDescriptor", hd, 0, 3, ints(1, B, H), ints(B * H, H, 1))
        n, nb, nr = size(), size(), size()
        check("GetRNNWeightSpaceSize", h, r, ref(n))
        check("GetRNNTempSpaceSizes", h, r, 1, x, ref(nb), ref(nr))
        work, res = [
            torch.empty(v.value, dtype=torch.uint8, device="cuda") for v in [nb, nr]
        ]

        def flat(items):
            return torch.cat([v.detach().flatten() for v in items])

        w = flat(net.parameters()).cuda()
        assert w.numel() * 4 == n.value
        md, bd = new("TensorDescriptor"), new("TensorDescriptor")
        mat, bias = ct.c_void_p(), ct.c_void_p()
        gates = [1, 1, 4, 3][mode]
        for i in range(gates * 2):
            check(
                "GetRNNWeightParams", h, r, 0, n, ptr(w), i, md, ref(mat), bd, ref(bias)
            )
            offset = (
                i * H * width_in
                if i < gates
                else gates * H * width_in + (i - gates) * H * H
            )
            assert mat.value == w.data_ptr() + 4 * offset
            assert bias.value == w.data_ptr() + 4 * (gates * H * (width_in + H) + i * H)
        a = torch.randn(T, B, width_in, requires_grad=True)
        hx, cx = [torch.randn(1, B, H, requires_grad=True) for _ in range(2)]
        out, state = net(a, (hx, cx) if mode == 2 else hx)
        refs = [out, *state] if mode == 2 else [out, state]
        grads = [torch.randn_like(v) for v in refs]
        torch.autograd.backward(refs, grads)
        ga, gh, gc = [v.detach().cuda() for v in [a, hx, cx]]
        go, gy, gcy = [torch.empty_like(v, device="cuda") for v in [out, hx, cx]]
        gdx, gdh, gdc = [torch.empty_like(v) for v in [ga, gh, gc]]
        cell = hd if mode == 2 else None

        def cp(t):
            return ptr(t) if mode == 2 else None

        scratch = (nb, ptr(work), nr, ptr(res))
        for train in (0, 1):
            check(
                "RNNForward",
                h,
                r,
                train,
                None,
                x,
                ptr(ga),
                y,
                ptr(go),
                hd,
                ptr(gh),
                ptr(gy),
                cell,
                cp(gc),
                cp(gcy),
                n,
                ptr(w),
                *scratch,
            )
            for v, z in zip([go, gy, gcy][: len(refs)], refs, strict=True):
                close(v, z)
        ggrads = [v.cuda() for v in grads]
        check(
            "RNNBackwardData_v8",
            h,
            r,
            None,
            y,
            ptr(go),
            ptr(ggrads[0]),
            x,
            ptr(gdx),
            hd,
            ptr(gh),
            ptr(ggrads[1]),
            ptr(gdh),
            cell,
            cp(gc),
            cp(ggrads[-1]),
            cp(gdc),
            n,
            ptr(w),
            *scratch,
        )
        close(gdx, a.grad)
        close(gdh, hx.grad)
        if mode == 2:
            close(gdc, cx.grad)
        dw = torch.empty_like(w)
        for add in [1, 0]:
            check(
                "RNNBackwardWeights_v8",
                h,
                r,
                add,
                None,
                x,
                ptr(ga),
                hd,
                ptr(gh),
                y,
                ptr(go),
                n,
                ptr(dw),
                *scratch,
            )
            close(dw, flat([p.grad for p in net.parameters()]) * (2 - add))
        torch.cuda.synchronize()
        print("Recurrent cell passed", mode)


if __name__ == "__main__":
    torch.manual_seed(288)
    torch.set_num_threads(2)
    for mode in range(4):
        run(mode)
