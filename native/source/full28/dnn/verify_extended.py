"""Compare new native C entry points with independent PyTorch CPU computations."""

import ctypes as ct
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_api import BAD, UNSUPPORTED, check, ptr  # noqa: E402

ref = ct.byref
one, zero = ref(ct.c_float(1)), ref(ct.c_float(0))
size = ct.c_size_t
integer = ct.c_int


class Perf(ct.Structure):
    _fields_ = [
        ("algo", integer),
        ("status", integer),
        ("time", ct.c_float),
        ("memory", size),
        ("determinism", integer),
        ("math", integer),
        ("reserved", integer * 3),
    ]


def ints(*args):
    return (integer * len(args))(*args)


def close(result, expected):
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-4, atol=2e-5)


def run():
    torch.manual_seed(286)
    torch.set_num_threads(2)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), ExitStack() as stack:

        def new(kind=""):
            p = ct.c_void_p()
            check("Create" + kind, ref(p))
            stack.callback(check, "Destroy" + kind, p)
            return p

        h = new()
        check("SetStream", h, ct.c_void_p(stream.cuda_stream))

        def desc(t):
            x = new("TensorDescriptor")
            check("SetTensorNdDescriptor", x, 0, 4, ints(*t.shape), ints(*t.stride()))
            d, s = ints(0, 0, 0, 0), ints(0, 0, 0, 0)
            count, dt = integer(), integer()
            check("GetTensorNdDescriptor", x, 4, ref(dt), ref(count), d, s)
            assert (
                count.value == 4
                and dt.value == 0
                and tuple(d) == t.shape
                and tuple(s) == t.stride()
            )
            return x

        def cpu(*shape):
            return torch.randn(*shape, requires_grad=True)

        src = cpu(2, 3, 6, 7)
        wt = cpu(4, 3, 3, 3)
        out = F.conv2d(src, wt, padding=1)
        dy = torch.randn_like(out)
        dx, dw = torch.autograd.grad(out, (src, wt), dy)
        x, y = desc(src), desc(out)
        check(
            "SetTensorNdDescriptor",
            x,
            0,
            4,
            ints(*src.shape),
            ints(1, 1, 1, 1),
            expected=UNSUPPORTED,
        )
        w = new("FilterDescriptor")
        check("SetFilterNdDescriptor", w, 0, 0, 4, ints(*wt.shape))
        d = ints(0, 0, 0, 0)
        dt, fmt, count = integer(), integer(), integer()
        check("GetFilterNdDescriptor", w, 4, ref(dt), ref(fmt), ref(count), d)
        assert tuple(d) == wt.shape and fmt.value == dt.value == 0 and count.value == 4
        c = new("ConvolutionDescriptor")
        check(
            "SetConvolutionNdDescriptor", c, 2, ints(1, 1), ints(1, 1), ints(1, 1), 1, 0
        )
        check("SetConvolutionMathType", c, 0)
        check("SetConvolutionMathType", c, 3, expected=UNSUPPORTED)
        gx, gw, gy = [v.detach().cuda() for v in (src, wt, dy)]
        for kind, first, a, second, b, dst, expected in [
            ("Forward", x, gx, w, gw, y, out),
            ("BackwardData", w, gw, y, gy, x, dx),
            ("BackwardFilter", x, gx, y, gy, w, dw),
        ]:
            perf = Perf()
            check(
                "GetConvolution" + kind + "Algorithm_v7",
                h,
                first,
                second,
                c,
                dst,
                1,
                ref(count),
                ref(perf),
            )
            assert (
                count.value == 1 and perf.algo == perf.status == 0 and perf.memory > 0
            )
            ws = torch.empty(perf.memory, dtype=torch.uint8, device="cuda")
            got = torch.empty_like(expected, device="cuda")
            args = (
                h,
                first,
                ptr(a),
                second,
                ptr(b),
                c,
                dst,
                ptr(got),
                1,
                ref(count),
                ref(perf),
                ptr(ws),
            )
            name = "FindConvolution" + kind + "AlgorithmEx"
            if os.environ.get("TINYDNN_TEST_ROOT"):
                check(name, *args, size(ws.numel() - 1))
                assert (
                    count.value == 1
                    and perf.memory == 0
                    and perf.algo == (3 if kind == "Forward" else 1)
                )
                close(got, expected)
            else:
                check(name, *args, size(ws.numel() - 1), expected=BAD)
            check(name, *args, size(ws.numel()))
            assert count.value == 1 and perf.time > 0
            close(got, expected)
        act = new("ActivationDescriptor")
        check("SetActivationDescriptor", act, 1, 1, ct.c_double(0))
        bias = torch.randn(1, 4, 1, 1)
        gb = bias.cuda()
        bd = desc(bias)
        for inplace in [False, True]:
            got = gy.clone() if inplace else torch.empty_like(gy)
            check(
                "ConvolutionBiasActivationForward",
                h,
                one,
                x,
                ptr(gx),
                w,
                ptr(gw),
                c,
                0,
                ptr(ws),
                size(ws.numel()),
                one,
                y,
                ptr(got if inplace else gy),
                bd,
                ptr(gb),
                act,
                y,
                ptr(got),
            )
            close(got, F.relu(out + dy + bias))
        print("Descriptor, algorithm and activation checks passed")

        param = desc(torch.empty(1, 3, 1, 1))
        scale, bias = cpu(3), cpu(3)
        s, b = scale.detach().cuda(), bias.detach().cuda()
        mean, inv, ds, db = [torch.empty_like(s) for _ in range(4)]
        rmean, rvar = torch.zeros(3), torch.ones(3)
        rm, rv = rmean.cuda(), rvar.cuda()
        bn = F.batch_norm(src, rmean, rvar, scale, bias, training=True)
        grad = torch.randn_like(bn)
        refs = torch.autograd.grad(bn, (src, scale, bias), grad)
        ggrad = grad.cuda()
        pred, gdx = torch.empty_like(gx), torch.empty_like(gx)
        for name, args in [
            ("ForwardTrainingExWorkspace", (x, None, x, param, None)),
            ("BackwardExWorkspace", (x, None, x, None, x, param, None)),
            ("TrainingExReserveSpace", (None, x)),
        ]:
            n = size(123)
            check("GetBatchNormalization" + name + "Size", h, 1, 0, *args, ref(n))
            assert n.value == 0
        eps = ct.c_double(1e-5)
        extra = (None, None, size(0), None, size(0))
        check(
            "BatchNormalizationForwardTrainingEx",
            h,
            1,
            0,
            one,
            zero,
            x,
            ptr(gx),
            None,
            None,
            x,
            ptr(pred),
            param,
            ptr(s),
            ptr(b),
            ct.c_double(0.1),
            ptr(rm),
            ptr(rv),
            eps,
            ptr(mean),
            ptr(inv),
            *extra,
        )
        close(pred, bn)
        close(rm, rmean)
        close(rv, rvar)
        check(
            "BatchNormalizationBackwardEx",
            h,
            1,
            0,
            one,
            zero,
            one,
            zero,
            x,
            ptr(gx),
            None,
            None,
            x,
            ptr(ggrad),
            None,
            None,
            x,
            ptr(gdx),
            param,
            ptr(s),
            ptr(b),
            ptr(ds),
            ptr(db),
            eps,
            ptr(mean),
            ptr(inv),
            *extra,
        )
        for v, r in zip((gdx, ds, db), refs, strict=True):
            close(v, r)
        print("Extended batch normalization checks passed")

        st = new("SpatialTransformerDescriptor")
        shape = (2, 3, 5, 8)
        check("SetSpatialTransformerNdDescriptor", st, 0, 0, 4, ints(*shape))
        theta = cpu(2, 2, 3)
        grid = F.affine_grid(theta, shape, align_corners=True)
        view = F.grid_sample(src, grid, align_corners=True)
        dy = torch.randn_like(view)
        dx, dg, dt = torch.autograd.grad(view, (src, grid, theta), dy)
        gt, gy = theta.detach().cuda(), dy.cuda()
        gg, gdg = [torch.empty_like(grid, device="cuda") for _ in range(2)]
        gdtheta = torch.empty_like(gt)
        dst = torch.empty_like(gy)
        y = desc(view)
        check("SpatialTfGridGeneratorForward", h, st, ptr(gt), ptr(gg))
        close(gg, grid)
        check(
            "SpatialTfSamplerForward",
            h,
            st,
            one,
            x,
            ptr(gx),
            ptr(gg),
            zero,
            y,
            ptr(dst),
        )
        close(dst, view)
        check(
            "SpatialTfSamplerBackward",
            h,
            st,
            one,
            x,
            ptr(gx),
            zero,
            x,
            ptr(gdx),
            one,
            y,
            ptr(gy),
            ptr(gg),
            zero,
            ptr(gdg),
        )
        close(gdx, dx)
        close(gdg, dg)
        check("SpatialTfGridGeneratorBackward", h, st, ptr(gdg), ptr(gdtheta))
        close(gdtheta, dt)
        stream.synchronize()
        print("Spatial transformer checks passed")


if __name__ == "__main__":
    run()
