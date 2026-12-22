"""Direct TinyDNN search and fused spatial BN via the public C ABI."""

import ctypes as ct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_extended import BAD, Perf, check, integer, ints, one, ptr, ref, size, zero  # noqa: E402


def run():
    torch.manual_seed(914)
    torch.set_num_threads(2)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), ExitStack() as stack:

        def new(kind=""):
            p = ct.c_void_p()
            check("Create" + kind, ref(p))
            stack.callback(check, "Destroy" + kind, p)
            return p

        def desc(t, code=0):
            p = new("TensorDescriptor")
            check("SetTensor4dDescriptor", p, 0, code, *t.shape)
            return p

        h = new()
        check("SetStream", h, ct.c_void_p(stream.cuda_stream))
        x = torch.randn(2, 6, 9, 11, requires_grad=True)
        w = torch.randn(8, 3, 3, 2, requires_grad=True)
        y = F.conv2d(x, w, stride=(2, 1), padding=(2, 1), dilation=(2, 1), groups=2)
        dy = torch.randn_like(y)
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        gx, gw, gy = [t.detach().cuda() for t in [x, w, dy]]
        xd, yd = desc(x), desc(y)
        wd = new("FilterDescriptor")
        check("SetFilterNdDescriptor", wd, 0, 0, 4, ints(*w.shape))
        c = new("ConvolutionDescriptor")
        check(
            "SetConvolutionNdDescriptor", c, 2, ints(2, 1), ints(2, 1), ints(2, 1), 1, 0
        )
        check("SetConvolutionGroupCount", c, 2)
        for kind, a, u, b, v, o, refout, algo in [
            ("Forward", xd, gx, wd, gw, yd, y, 3),
            ("BackwardData", wd, gw, yd, gy, xd, dx, 1),
            ("BackwardFilter", xd, gx, yd, gy, wd, dw, 1),
        ]:
            count = integer()
            perf = (Perf * 2)()
            check(
                "GetConvolution" + kind + "Algorithm_v7",
                h,
                a,
                b,
                c,
                o,
                2,
                ref(count),
                perf,
            )
            assert count.value == 2 and [p.algo for p in perf] == [0, algo]
            assert perf[1].memory == 0 and perf[1].determinism == 1
            space = size(99)
            check(
                "GetConvolution" + kind + "WorkspaceSize",
                h,
                a,
                b,
                c,
                o,
                algo,
                ref(space),
            )
            assert space.value == 0
            out = torch.randn_like(refout, device="cuda")
            prev = out.cpu()
            args = (
                h,
                ref(ct.c_float(0.75)),
                a,
                ptr(u),
                b,
                ptr(v),
                c,
                algo,
                None,
                size(0),
                ref(ct.c_float(0.25)),
                o,
                ptr(out),
            )
            check("Convolution" + kind, *args)
            torch.testing.assert_close(
                out.cpu(), 0.75 * refout + 0.25 * prev, atol=3e-5, rtol=1e-4
            )
            ws = torch.empty(perf[0].memory, device="cuda", dtype=torch.uint8)
            for n in (0, ws.numel() - 1, ws.numel()):
                check(
                    "FindConvolution" + kind + "AlgorithmEx",
                    h,
                    a,
                    ptr(u),
                    b,
                    ptr(v),
                    c,
                    o,
                    ptr(out),
                    2,
                    ref(count),
                    perf,
                    ptr(ws) if n else None,
                    size(n),
                )
                assert count.value == (2 if n == ws.numel() else 1)
                found = list(perf)[: count.value]
                assert sorted(p.algo for p in found) == (
                    [0, algo] if len(found) == 2 else [algo]
                )
                assert all(p.time > 0 for p in found)
                assert found[0].time <= found[-1].time
                torch.testing.assert_close(out.cpu(), refout, atol=3e-5, rtol=1e-4)
        print("Direct grouped convolution, scaling and workspace-aware search passed")
        param = desc(torch.empty(1, 6, 1, 1))
        eps = ct.c_double(1e-5)
        act = new("ActivationDescriptor")
        for dtype, code, tol in [
            (torch.float, 0, 4e-5),
            (torch.half, 2, 0.003),
            (torch.bfloat16, 9, 0.025),
        ]:
            for mode in [1, 2]:
                for activation in [1, 5]:
                    check("SetActivationDescriptor", act, activation, 1, ct.c_double(0))
                    a, z = [
                        torch.randn(3, 6, 5, 7).to(dtype).float().requires_grad_()
                        for _ in range(2)
                    ]
                    s, b = [torch.randn(6, requires_grad=True) for _ in range(2)]
                    m, v = torch.zeros(6), torch.ones(6)
                    rm, rv = m.cuda(), v.cuda()
                    expected = F.batch_norm(a, m, v, s, b, training=True, momentum=0.2)
                    if mode == 2:
                        expected = expected + z
                    if activation == 1:
                        expected = expected.relu()
                    grad = torch.randn_like(a).to(dtype)
                    expected.backward(grad.float())
                    ga, gz = [t.detach().to("cuda", dtype) for t in (a, z)]
                    gs, gb = [t.detach().cuda() for t in (s, b)]
                    sm, si, ds, db = [torch.empty_like(gs) for _ in range(4)]
                    out, da, dz = [torch.empty_like(ga) for _ in range(3)]
                    go = grad.cuda()
                    d = desc(a, code)
                    zd = d if mode == 2 else None
                    n = size(99)
                    for name, descs in [
                        ("ForwardTrainingExWorkspace", (d, zd, d, param, act)),
                        ("BackwardExWorkspace", (d, d, d, zd, d, param, act)),
                    ]:
                        check(
                            "GetBatchNormalization" + name + "Size",
                            h,
                            1,
                            mode,
                            *descs,
                            ref(n),
                        )
                        assert n.value == 0
                    check(
                        "GetBatchNormalizationTrainingExReserveSpaceSize",
                        h,
                        1,
                        mode,
                        act,
                        d,
                        ref(n),
                    )
                    assert n.value == a.numel()
                    mask = torch.empty(n.value, device="cuda", dtype=torch.uint8)
                    extra = (act, None, size(0), ptr(mask))
                    forward = (
                        h,
                        1,
                        mode,
                        one,
                        zero,
                        d,
                        ptr(ga),
                        zd,
                        ptr(gz) if zd else None,
                        d,
                        ptr(out),
                        param,
                        ptr(gs),
                        ptr(gb),
                        ct.c_double(0.2),
                        ptr(rm),
                        ptr(rv),
                        eps,
                        ptr(sm),
                        ptr(si),
                        *extra,
                    )
                    check(
                        "BatchNormalizationForwardTrainingEx",
                        *forward,
                        size(n.value - 1),
                        expected=BAD,
                    )
                    check("BatchNormalizationForwardTrainingEx", *forward, n)
                    backward = (
                        h,
                        1,
                        mode,
                        one,
                        zero,
                        one,
                        zero,
                        d,
                        ptr(ga),
                        d,
                        ptr(out),
                        d,
                        ptr(go),
                        zd,
                        ptr(dz) if zd else None,
                        d,
                        ptr(da),
                        param,
                        ptr(gs),
                        ptr(gb),
                        ptr(ds),
                        ptr(db),
                        eps,
                        ptr(sm),
                        ptr(si),
                        *extra,
                    )
                    check(
                        "BatchNormalizationBackwardEx",
                        *backward,
                        size(n.value - 1),
                        expected=BAD,
                    )
                    check("BatchNormalizationBackwardEx", *backward, n)
                    pairs = [
                        (out, expected),
                        (da, a.grad),
                        (ds, s.grad),
                        (db, b.grad),
                        (rm, m),
                        (rv, v),
                    ]
                    if zd:
                        pairs.append((dz, z.grad))
                    for left, right in pairs:
                        torch.testing.assert_close(
                            left.float().cpu(), right, atol=tol, rtol=tol
                        )
        print("12 fused spatial normalization forward and backward checks passed")


if __name__ == "__main__":
    run()
