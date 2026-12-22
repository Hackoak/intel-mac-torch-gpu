"""Force each transform direction and validate it against CPU autograd."""

import ctypes as ct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_extended import UNSUPPORTED, Perf, check, integer, ints, ptr, ref, size  # noqa: E402


def run():
    torch.manual_seed(308)
    torch.set_num_threads(2)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), ExitStack() as stack:

        def new(kind=""):
            p = ct.c_void_p()
            check("Create" + kind, ref(p))
            stack.callback(check, "Destroy" + kind, p)
            return p

        def desc(x):
            d = new("TensorDescriptor")
            check("SetTensor4dDescriptor", d, 0, 0, *x.shape)
            return d

        h = new()
        check("SetStream", h, ct.c_void_p(stream.cuda_stream))
        tested = 0
        for height, width, fh, fw, pad, groups in [
            (5, 7, 3, 3, 0, 1),
            (17, 31, 3, 3, 1, 2),
            (14, 14, 3, 3, 2, 4),
            (19, 23, 5, 2, 1, 2),
            (9, 11, 9, 9, 4, 1),
        ]:
            x = torch.randn(2, 4, height, width, requires_grad=True)
            w = torch.randn(8, 4 // groups, fh, fw, requires_grad=True)
            y = F.conv2d(x, w, padding=pad, groups=groups)
            dy = torch.randn_like(y)
            dx, dw = torch.autograd.grad(y, (x, w), dy)
            gx, gw, gy = [t.detach().cuda() for t in (x, w, dy)]
            xd, yd = desc(x), desc(y)
            wd = new("FilterDescriptor")
            check("SetFilterNdDescriptor", wd, 0, 0, 4, ints(*w.shape))
            c = new("ConvolutionDescriptor")
            check(
                "SetConvolutionNdDescriptor",
                c,
                2,
                ints(pad, pad),
                ints(1, 1),
                ints(1, 1),
                1,
                0,
            )
            check("SetConvolutionGroupCount", c, groups)
            for kind, a, u, b, v, o, target, fft, wino in [
                ("Forward", xd, gx, wd, gw, yd, y, 5, 6),
                ("BackwardData", wd, gw, yd, gy, xd, dx, 3, 4),
                ("BackwardFilter", xd, gx, yd, gy, wd, dw, 6, 5),
            ]:
                count = integer()
                prefix = "GetConvolution" + kind
                check(prefix + "AlgorithmMaxCount", h, ref(count))
                assert count.value == 4
                perf = (Perf * 4)()
                check(prefix + "Algorithm_v7", h, a, b, c, o, 4, ref(count), perf)
                options = [fft, wino] if (fh, fw) == (3, 3) else [fft]
                assert [p.algo for p in perf[2 : count.value]] == options
                space = size(99)
                if wino not in options:
                    check(
                        prefix + "WorkspaceSize",
                        h,
                        a,
                        b,
                        c,
                        o,
                        wino,
                        ref(space),
                        expected=UNSUPPORTED,
                    )
                for algo in options:
                    check(prefix + "WorkspaceSize", h, a, b, c, o, algo, ref(space))
                    assert not space.value
                    out = torch.randn_like(target, device="cuda")
                    prev = out.cpu()
                    check(
                        "Convolution" + kind,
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
                    torch.testing.assert_close(
                        out.cpu(),
                        0.75 * target + 0.25 * prev,
                        atol=2e-4,
                        rtol=1e-4,
                        msg=lambda msg: f"{kind} {algo} {height} {msg}",
                    )
                    tested += 1
                ws = torch.empty(perf[0].memory, device="cuda", dtype=torch.uint8)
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
                    4,
                    ref(count),
                    perf,
                    ptr(ws),
                    size(ws.numel()),
                )
                times = [p.time for p in perf[: count.value]]
                assert (
                    count.value == 2 + len(options)
                    and times == sorted(times)
                    and min(times) > 0
                )
        assert tested == 24
        print(
            "24 tiled FFT and Winograd convolution forward and gradient checks passed"
        )


if __name__ == "__main__":
    run()
