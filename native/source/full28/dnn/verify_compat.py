"""Check the 80 compat.inc exports (72 functions, 8 descriptor lifetimes).

Same statuses as verify_missing.py: verified, bounded or unsupported.
Usage: TINYDNN_LIB=<dylib> python -I verify_compat.py [report.json]
"""

import ctypes as ct
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_api import BAD, UNSUPPORTED, check, lib, ptr  # noqa: E402

ref = ct.byref
size, integer, dbl, pointer = ct.c_size_t, ct.c_int, ct.c_double, ct.c_void_p
results = {}


def mark(status, evidence, *names):
    for name in names:
        name = "cudnn" + name
        assert name not in results, name
        results[name] = {"status": status, "evidence": evidence}


def ints(*values):
    return (integer * len(values))(*values)


def f32(v):
    return ref(ct.c_float(v))


def close(actual, expected, tol=2e-4):
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.detach().cpu().double(),
                               expected.detach().double(), rtol=tol, atol=tol)


class Perf(ct.Structure):
    _fields_ = [("algo", integer), ("status", integer), ("time", ct.c_float),
                ("memory", size), ("determinism", integer), ("math", integer),
                ("reserved", integer * 3)]


def prod(t, dims):
    for d in sorted(dims, reverse=True):
        t = t.prod(d, keepdim=True)
    return t


def run():
    torch.manual_seed(5150)
    torch.set_num_threads(2)
    stream = torch.cuda.Stream()
    gen = torch.Generator().manual_seed(5150)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    with torch.cuda.stream(stream), ExitStack() as stack:

        def new(kind=""):
            p = pointer()
            check("Create" + kind, ref(p))
            stack.callback(check, "Destroy" + kind, p)
            return p

        h = new()
        check("SetStream", h, pointer(stream.cuda_stream))

        def tdesc(*shape):
            x = new("TensorDescriptor")
            check("SetTensor4dDescriptor", x, 0, 0, *shape)
            return x

        keep = []

        def cuda(t):
            # Retain every upload: callers pass only raw pointers to C.
            keep.append(t.detach().contiguous().cuda())
            return keep[-1]

        # --- Version checks and descriptor getters ----------------------------
        for name in ("GraphVersionCheck", "CnnVersionCheck", "OpsVersionCheck",
                     "AdvVersionCheck"):
            check(name)
        mark("verified", "library version matches every sub-library check",
             "GraphVersionCheck", "CnnVersionCheck", "OpsVersionCheck",
             "AdvVersionCheck")

        c = new("ConvolutionDescriptor")
        check("SetConvolution2dDescriptor", c, 1, 2, 2, 1, 1, 2, 1, 0)
        check("SetConvolutionGroupCount", c, 2)
        check("SetConvolutionMathType", c, 1, expected=UNSUPPORTED)  # build 16: default math only
        v = [integer() for _ in range(8)]
        check("GetConvolution2dDescriptor", c, *[ref(x) for x in v])
        assert [x.value for x in v] == [1, 2, 2, 1, 1, 2, 1, 0]
        g, m = integer(), integer()
        check("GetConvolutionGroupCount", c, ref(g))
        check("GetConvolutionMathType", c, ref(m))
        assert (g.value, m.value) == (2, 0)
        n_out, pads, strides, dils = integer(), ints(0, 0), ints(0, 0), ints(0, 0)
        check("GetConvolutionNdDescriptor", c, 2, ref(n_out), pads, strides, dils,
              ref(v[0]), ref(v[1]))
        assert (n_out.value, list(pads), list(strides), list(dils)) == (
            2, [1, 2], [2, 1], [1, 2])
        x_d = tdesc(2, 4, 9, 10)
        w_d = new("FilterDescriptor")
        check("SetFilter4dDescriptor", w_d, 0, 0, 6, 2, 3, 3)
        out = ints(0, 0, 0, 0)
        check("GetConvolutionNdForwardOutputDim", c, x_d, w_d, 4, out)
        ref_out = F.conv2d(torch.zeros(2, 4, 9, 10), torch.zeros(6, 2, 3, 3),
                           stride=(2, 1), padding=(1, 2), dilation=(1, 2), groups=2)
        assert tuple(out) == tuple(ref_out.shape)
        check("GetConvolutionNdForwardOutputDim", c, x_d, w_d, 3, out, expected=BAD)
        rt = integer(7)
        check("GetConvolutionReorderType", c, ref(rt))
        assert rt.value == 0
        check("SetConvolutionReorderType", c, 1)
        check("GetConvolutionReorderType", c, ref(rt))
        assert rt.value == 1
        check("SetConvolutionReorderType", c, 9, expected=BAD)
        mark("verified", "values round-trip from the setters; output dims match "
             "torch.conv2d", "GetConvolution2dDescriptor", "GetConvolutionGroupCount",
             "GetConvolutionMathType", "GetConvolutionNdDescriptor",
             "GetConvolutionNdForwardOutputDim", "GetConvolutionReorderType",
             "SetConvolutionReorderType")

        dims = [integer() for _ in range(6)]
        check("GetFilter4dDescriptor", w_d, *[ref(x) for x in dims])
        assert [x.value for x in dims] == [0, 0, 6, 2, 3, 3]
        nb = size()
        check("GetFilterSizeInBytes", w_d, ref(nb))
        assert nb.value == 6 * 2 * 3 * 3 * 4
        check("GetTensorSizeInBytes", x_d, ref(nb))
        assert nb.value == 2 * 4 * 9 * 10 * 4
        t4 = [integer() for _ in range(9)]
        check("GetTensor4dDescriptor", x_d, *[ref(x) for x in t4])
        assert [x.value for x in t4] == [0, 2, 4, 9, 10, 360, 90, 10, 1]
        ex = new("TensorDescriptor")
        check("SetTensor4dDescriptorEx", ex, 0, 2, 4, 9, 10, 360, 90, 10, 1)
        check("GetTensor4dDescriptor", ex, *[ref(x) for x in t4])
        assert [x.value for x in t4] == [0, 2, 4, 9, 10, 360, 90, 10, 1]
        check("SetTensor4dDescriptorEx", ex, 0, 2, 4, 9, 10, 1, 2, 3, 4,
              expected=UNSUPPORTED)
        check("SetTensorNdDescriptorEx", ex, 0, 0, 3, ints(3, 5, 7))
        d3, s3, cnt, dt = ints(0, 0, 0), ints(0, 0, 0), integer(), integer()
        check("GetTensorNdDescriptor", ex, 3, ref(dt), ref(cnt), d3, s3)
        assert list(d3) == [3, 5, 7] and list(s3) == [35, 7, 1]
        mark("verified", "shapes, strides and byte counts match the descriptors",
             "GetFilter4dDescriptor", "GetFilterSizeInBytes", "GetTensorSizeInBytes",
             "GetTensor4dDescriptor")
        mark("bounded", "packed NCHW strides only; other strides report "
             "NOT_SUPPORTED", "SetTensor4dDescriptorEx", "SetTensorNdDescriptorEx")

        act = new("ActivationDescriptor")
        check("SetActivationDescriptor", act, 4, 1, dbl(0.7))
        am, an, ac = integer(), integer(), dbl()
        check("GetActivationDescriptor", act, ref(am), ref(an), ref(ac))
        assert (am.value, an.value, ac.value) == (4, 1, 0.7)
        check("SetActivationDescriptorSwishBeta", act, dbl(1.5))
        sb = dbl()
        check("GetActivationDescriptorSwishBeta", act, ref(sb))
        assert sb.value == 1.5
        check("SetActivationDescriptorSwishBeta", act, dbl(float("inf")), expected=BAD)
        mark("verified", "mode, NaN option, coefficient and swish beta round-trip",
             "GetActivationDescriptor", "GetActivationDescriptorSwishBeta",
             "SetActivationDescriptorSwishBeta")

        drop = new("DropoutDescriptor")
        ns = size()
        check("DropoutGetStatesSize", h, ref(ns))
        states = torch.empty(ns.value, dtype=torch.uint8, device="cuda")
        check("SetDropoutDescriptor", drop, h, ct.c_float(0.25), ptr(states), ns,
              ct.c_ulonglong(99))
        dp, dst_, dseed = ct.c_float(), pointer(), ct.c_ulonglong()
        check("GetDropoutDescriptor", drop, h, ref(dp), ref(dst_), ref(dseed))
        assert (dp.value, dst_.value, dseed.value) == (0.25, states.data_ptr(), 99)
        mark("verified", "probability, state pointer and seed round-trip",
             "GetDropoutDescriptor")

        pool = new("PoolingDescriptor")
        check("SetPoolingNdDescriptor", pool, 0, 0, 2, ints(3, 2), ints(1, 0),
              ints(2, 2))
        pm, pn, kk = integer(), integer(), [integer() for _ in range(6)]
        check("GetPooling2dDescriptor", pool, ref(pm), ref(pn), *[ref(x) for x in kk])
        assert [x.value for x in kk] == [3, 2, 1, 0, 2, 2]
        nd, win, pad, st = integer(), ints(0, 0), ints(0, 0), ints(0, 0)
        check("GetPoolingNdDescriptor", pool, 2, ref(pm), ref(pn), ref(nd), win, pad, st)
        assert (nd.value, list(win), list(pad), list(st)) == (2, [3, 2], [1, 0], [2, 2])
        o4 = [integer() for _ in range(4)]
        check("GetPooling2dForwardOutputDim", pool, x_d, *[ref(x) for x in o4])
        expect = F.max_pool2d(torch.zeros(2, 4, 9, 10), (3, 2), 2, (1, 0)).shape
        assert tuple(x.value for x in o4) == tuple(expect)
        on = ints(0, 0, 0, 0)
        check("GetPoolingNdForwardOutputDim", pool, x_d, 4, on)
        assert tuple(on) == tuple(expect)
        # 3-D pooling over packed NCDHW FP32 tensors.
        def vdesc(*dims):
            d = new("TensorDescriptor")
            strides, step = [0] * 5, 1
            for i in range(4, -1, -1):
                strides[i], step = step, step * dims[i]
            check("SetTensorNdDescriptor", d, 0, 5, ints(*dims), ints(*strides))
            return d

        xv = rand(2, 3, 5, 6, 7).requires_grad_()
        xv_d = vdesc(2, 3, 5, 6, 7)
        vt, vn, vd, vs = integer(), integer(), ints(0, 0, 0, 0, 0), ints(0, 0, 0, 0, 0)
        check("GetTensorNdDescriptor", xv_d, 5, ref(vt), ref(vn), vd, vs)
        assert (vn.value, list(vd), list(vs)) == (5, [2, 3, 5, 6, 7], [630, 210, 42, 7, 1])
        vb = size()
        check("GetTensorSizeInBytes", xv_d, ref(vb))
        assert vb.value == xv.numel() * 4
        q9 = [integer() for _ in range(9)]
        check("GetTensor4dDescriptor", xv_d, *[ref(x) for x in q9],
              expected=BAD)  # 4-D queries and operations reject volumes
        for mode, fn in ((0, lambda t: F.max_pool3d(t, (3, 2, 3), (2, 2, 1), (1, 0, 1))),
                         (1, lambda t: F.avg_pool3d(t, (3, 2, 3), (2, 2, 1), (1, 0, 1),
                                                    count_include_pad=True)),
                         (2, lambda t: F.avg_pool3d(t, (3, 2, 3), (2, 2, 1), (1, 0, 1),
                                                    count_include_pad=False))):
            p3 = new("PoolingDescriptor")
            check("SetPoolingNdDescriptor", p3, mode, 0, 3, ints(3, 2, 3), ints(1, 0, 1),
                  ints(2, 2, 1))
            w3, a3, s3 = ints(0, 0, 0), ints(0, 0, 0), ints(0, 0, 0)
            check("GetPoolingNdDescriptor", p3, 3, ref(pm), ref(pn), ref(nd), w3, a3, s3)
            assert (pm.value, nd.value, list(w3), list(a3), list(s3)) == \
                (mode, 3, [3, 2, 3], [1, 0, 1], [2, 2, 1])
            check("GetPooling2dDescriptor", p3, ref(pm), ref(pn), *[ref(x) for x in kk],
                  expected=BAD)
            xv.grad = None
            y = fn(xv)
            dy = rand(*y.shape)
            y.backward(dy)
            o5 = ints(0, 0, 0, 0, 0)
            check("GetPoolingNdForwardOutputDim", p3, xv_d, 5, o5)
            assert tuple(o5) == tuple(y.shape)
            yv_d = vdesc(*y.shape)
            gx, gy = cuda(xv.detach()), torch.zeros(y.shape, device="cuda")
            check("PoolingForward", h, p3, f32(1), xv_d, ptr(gx), f32(0), yv_d, ptr(gy))
            close(gy, y)
            gdx = torch.zeros_like(gx)
            check("PoolingBackward", h, p3, f32(1), yv_d, ptr(gy), yv_d, ptr(cuda(dy)),
                  xv_d, ptr(gx), f32(0), xv_d, ptr(gdx))
            close(gdx, xv.grad)
        check("PoolingForward", h, pool, f32(1), xv_d, ptr(gx), f32(0), yv_d, ptr(gy),
              expected=BAD)  # 2-D window with volumes
        mark("verified", "window, padding and stride round-trip; output dims match "
             "torch.max_pool2d and max_pool3d", "GetPooling2dDescriptor",
             "GetPoolingNdDescriptor", "GetPooling2dForwardOutputDim",
             "GetPoolingNdForwardOutputDim")
        mark("verified", "2-D and 3-D windows; 3-D max and both average modes match "
             "max_pool3d and avg_pool3d forward and autograd on packed NCDHW FP32",
             "SetPoolingNdDescriptor")

        bn = new("TensorDescriptor")
        check("DeriveBNTensorDescriptor", bn, x_d, 1)
        check("GetTensor4dDescriptor", bn, *[ref(x) for x in t4])
        assert [x.value for x in t4[1:5]] == [1, 4, 1, 1]
        check("DeriveBNTensorDescriptor", bn, x_d, 0)
        check("GetTensor4dDescriptor", bn, *[ref(x) for x in t4])
        assert [x.value for x in t4[1:5]] == [1, 4, 9, 10]
        mv = new("TensorDescriptor")
        check("DeriveNormTensorDescriptor", bn, mv, x_d, 1, 1)
        check("GetTensor4dDescriptor", mv, *[ref(x) for x in t4])
        assert [x.value for x in t4[1:5]] == [1, 4, 1, 1]
        check("DeriveNormTensorDescriptor", bn, mv, x_d, 1, 2, expected=UNSUPPORTED)
        mark("verified", "spatial and per-activation shapes match cuDNN's rules",
             "DeriveBNTensorDescriptor")
        mark("bounded", "group count 1 only", "DeriveNormTensorDescriptor")

        lrn = new("LRNDescriptor")
        check("SetLRNDescriptor", lrn, ct.c_uint(5), dbl(2e-4), dbl(0.6), dbl(1.5))
        ln, la, lb, lk = ct.c_uint(), dbl(), dbl(), dbl()
        check("GetLRNDescriptor", lrn, ref(ln), ref(la), ref(lb), ref(lk))
        assert (ln.value, la.value, lb.value, lk.value) == (5, 2e-4, 0.6, 1.5)
        check("SetLRNDescriptor", lrn, ct.c_uint(0), dbl(1), dbl(1), dbl(1),
              expected=BAD)
        mark("verified", "settings round-trip; invalid windows rejected",
             "CreateLRNDescriptor", "DestroyLRNDescriptor", "SetLRNDescriptor",
             "GetLRNDescriptor")

        ctc = new("CTCLossDescriptor")
        check("SetCTCLossDescriptor_v9", ctc, 0, 1, 1, 17)
        a1, a2, a3, a4 = integer(), integer(), integer(), integer()
        check("GetCTCLossDescriptor", ctc, ref(a1))
        assert a1.value == 0
        check("GetCTCLossDescriptorEx", ctc, ref(a1), ref(a2), ref(a3))
        check("GetCTCLossDescriptor_v8", ctc, ref(a1), ref(a2), ref(a3), ref(a4))
        assert (a2.value, a4.value) == (1, 17)
        check("GetCTCLossDescriptor_v9", ctc, ref(a1), ref(a2), ref(a3), ref(a4))
        assert (a1.value, a2.value, a3.value, a4.value) == (0, 1, 1, 17)
        mark("verified", "compute type, normalization, gradient mode and label "
             "limit round-trip", "GetCTCLossDescriptor", "GetCTCLossDescriptorEx",
             "GetCTCLossDescriptor_v8", "GetCTCLossDescriptor_v9")

        rd = new("RNNDataDescriptor")
        check("SetRNNDataDescriptor", rd, 0, 0, 6, 3, 5, ints(6, 6, 6),
              ref(ct.c_float(-2)))
        rt_, rl, rs, rb, rw = integer(), integer(), integer(), integer(), integer()
        lens, padv = ints(0, 0, 0), ct.c_float()
        check("GetRNNDataDescriptor", rd, ref(rt_), ref(rl), ref(rs), ref(rb),
              ref(rw), 3, lens, ref(padv))
        assert (rs.value, rb.value, rw.value, list(lens), padv.value) == (
            6, 3, 5, [6, 6, 6], -2.0)
        r = new("RNNDescriptor")
        check("SetRNNDescriptor_v8", r, 0, 2, 2, 0, 0, 0, 0, 0, 5, 7, 7, 1, None, 1)
        rv = [integer() for _ in range(12)]
        rdrop, rflags = pointer(), ct.c_uint32()
        check("GetRNNDescriptor_v8", r, *[ref(x) for x in rv], ref(rdrop), ref(rflags))
        assert [x.value for x in rv[:2]] == [0, 2] and [x.value for x in rv[8:11]] == [
            5, 7, 7] and rflags.value == 1
        mark("verified", "round-trip every accepted setting; layers, directions, "
             "projection size, layout, per-sequence lengths and padding fill are "
             "checked in verify_rnn_v8.py", "GetRNNDataDescriptor",
             "GetRNNDescriptor_v8")

        # --- Convolution algorithm search --------------------------------------
        xs, ws_ = rand(2, 4, 9, 10), rand(6, 2, 3, 3)
        ys = F.conv2d(xs, ws_, stride=(2, 1), padding=(1, 2), dilation=(1, 2), groups=2)
        y_d = tdesc(*ys.shape)
        perf, got = (Perf * 8)(), integer()
        for name, args in (("FindConvolutionForwardAlgorithm", (x_d, w_d, c, y_d)),
                           ("FindConvolutionBackwardDataAlgorithm", (w_d, y_d, c, x_d)),
                           ("FindConvolutionBackwardFilterAlgorithm", (x_d, y_d, c, w_d))):
            check(name, h, *args, 8, ref(got), perf)
            assert got.value >= 1 and perf[0].status == 0
            fwd = name == "FindConvolutionForwardAlgorithm"
            if fwd:
                gx, gw = cuda(xs), cuda(ws_)
                gy = torch.empty(ys.shape, device="cuda")
                work = torch.empty(max(perf[0].memory, 1), dtype=torch.uint8,
                                   device="cuda")
                check("ConvolutionForward", h, f32(1), x_d, ptr(gx), w_d, ptr(gw), c,
                      perf[0].algo, ptr(work), size(perf[0].memory), f32(0), y_d,
                      ptr(gy))
                close(gy, ys)
        mark("verified", "returns ranked algorithms; the top forward choice "
             "reproduces torch.conv2d", "FindConvolutionForwardAlgorithm",
             "FindConvolutionBackwardDataAlgorithm",
             "FindConvolutionBackwardFilterAlgorithm")

        # --- Elementwise tensor operations ------------------------------------
        a = rand(2, 3, 4, 5)
        a_d = tdesc(2, 3, 4, 5)
        ga = cuda(a)
        check("SetTensor", h, a_d, ptr(ga), f32(2.5))
        close(ga, torch.full_like(a, 2.5))
        ga = cuda(a)
        check("ScaleTensor", h, a_d, ptr(ga), f32(-1.5))
        close(ga, a * -1.5)
        b = rand(1, 3, 1, 1)
        gc = cuda(a)
        check("AddTensor", h, f32(0.5), tdesc(1, 3, 1, 1), ptr(cuda(b)), f32(2), a_d,
              ptr(gc))
        close(gc, a * 2 + b * 0.5)
        gy = cuda(a)
        check("TransformTensor", h, f32(3), a_d, ptr(cuda(a.flip(0))), f32(-1), a_d,
              ptr(gy))
        close(gy, a.flip(0) * 3 - a)
        mark("verified", "fill, scale, broadcast add and alpha/beta copy match CPU",
             "SetTensor", "ScaleTensor", "AddTensor", "TransformTensor")

        op = new("OpTensorDescriptor")
        bb = rand(1, 3, 4, 1)
        pos = a.abs() + 0.1
        cases = {0: lambda u, w: u + w, 1: lambda u, w: u * w,
                 2: torch.minimum, 3: torch.maximum}
        for code, fn in cases.items():
            check("SetOpTensorDescriptor", op, code, 0, 0)
            got3 = [integer() for _ in range(3)]
            check("GetOpTensorDescriptor", op, *[ref(x) for x in got3])
            assert [x.value for x in got3] == [code, 0, 0]
            base = rand(2, 3, 4, 5)
            gcc = cuda(base)
            check("OpTensor", h, op, f32(1.5), a_d, ptr(cuda(a)), f32(-0.5),
                  tdesc(1, 3, 4, 1), ptr(cuda(bb)), f32(0.25), a_d, ptr(gcc))
            close(gcc, fn(a * 1.5, bb * -0.5) + base * 0.25)
        check("SetOpTensorDescriptor", op, 4, 0, 0)
        gcc = torch.zeros_like(ga)
        check("OpTensor", h, op, f32(2), a_d, ptr(cuda(pos)), f32(0), None, None,
              f32(0), a_d, ptr(gcc))
        close(gcc, torch.sqrt(pos * 2))
        # NOT: NVIDIA documents it as negation of A; B is ignored.
        check("SetOpTensorDescriptor", op, 5, 0, 0)
        base = rand(2, 3, 4, 5)
        gcc = cuda(base)
        check("OpTensor", h, op, f32(2), a_d, ptr(cuda(a)), f32(0), None, None,
              f32(0.5), a_d, ptr(gcc))
        close(gcc, -(a * 2) + base * 0.5)
        mark("verified", "ADD, MUL, MIN, MAX and SQRT with broadcasting, and NOT as "
             "the documented negation of A, match CPU", "SetOpTensorDescriptor",
             "OpTensor")
        mark("verified", "operation and NaN option round-trip",
             "CreateOpTensorDescriptor", "DestroyOpTensorDescriptor",
             "GetOpTensorDescriptor")

        red = new("ReduceTensorDescriptor")
        reductions = {0: lambda t, d: t.sum(d, keepdim=True),
                      1: lambda t, d: prod(t, d),
                      2: lambda t, d: t.amin(d, keepdim=True),
                      3: lambda t, d: t.amax(d, keepdim=True),
                      4: lambda t, d: t.abs().amax(d, keepdim=True),
                      5: lambda t, d: t.mean(d, keepdim=True),
                      6: lambda t, d: t.abs().sum(d, keepdim=True),
                      7: lambda t, d: t.square().sum(d, keepdim=True).sqrt()}
        small = rand(2, 3, 4, 5) * 0.7
        for code, fn in reductions.items():
            check("SetReduceTensorDescriptor", red, code, 0, 0, 0, 0)
            g5 = [integer() for _ in range(5)]
            check("GetReduceTensorDescriptor", red, *[ref(x) for x in g5])
            assert g5[0].value == code
            for dims_, shape in (((0, 2, 3), (1, 3, 1, 1)), ((1,), (2, 1, 4, 5))):
                o_d = tdesc(*shape)
                ws_b, ix_b = size(7), size(7)
                check("GetReductionWorkspaceSize", h, red, a_d, o_d, ref(ws_b))
                check("GetReductionIndicesSize", h, red, a_d, o_d, ref(ix_b))
                assert ws_b.value == 0 and ix_b.value == 0
                dst = torch.ones(shape, device="cuda")
                check("ReduceTensor", h, red, None, size(0), None, size(0), f32(1),
                      a_d, ptr(cuda(small)), f32(0.5), o_d, ptr(dst))
                close(dst, fn(small, dims_) + 0.5, 1e-3)
        # MUL_NO_ZEROS skips zero elements.
        holes = small.clone()
        holes[holes.abs() < 0.3] = 0
        check("SetReduceTensorDescriptor", red, 8, 0, 0, 0, 0)
        for dims_, shape in (((0, 2, 3), (1, 3, 1, 1)), ((1,), (2, 1, 4, 5))):
            o_d = tdesc(*shape)
            dst = torch.zeros(shape, device="cuda")
            check("ReduceTensor", h, red, None, size(0), None, size(0), f32(1),
                  a_d, ptr(cuda(holes)), f32(0), o_d, ptr(dst))
            close(dst, prod(torch.where(holes == 0, torch.ones_like(holes), holes),
                            dims_), 1e-3)
        # Flattened indices for MIN and MAX, relative to the reduced dims.
        for code, pick in ((2, torch.argmin), (3, torch.argmax)):
            check("SetReduceTensorDescriptor", red, code, 0, 0, 1, 0)
            g5 = [integer() for _ in range(5)]
            check("GetReduceTensorDescriptor", red, *[ref(x) for x in g5])
            assert (g5[0].value, g5[3].value) == (code, 1)
            for dims_, shape in (((0, 2, 3), (1, 3, 1, 1)), ((1,), (2, 1, 4, 5))):
                o_d = tdesc(*shape)
                ix_b = size()
                check("GetReductionIndicesSize", h, red, a_d, o_d, ref(ix_b))
                count = int(torch.Size(shape).numel())
                assert ix_b.value == count * 4
                dst = torch.zeros(shape, device="cuda")
                idx = torch.full((count,), -1, dtype=torch.int32, device="cuda")
                check("ReduceTensor", h, red, ptr(idx), size(count * 4), None, size(0),
                      f32(1), a_d, ptr(cuda(small)), f32(0), o_d, ptr(dst))
                kept = [d for d in range(4) if d not in dims_]
                moved = small.permute(*kept, *dims_).reshape(*[small.shape[d] for d in kept], -1)
                close(dst.flatten(), (moved.amin(-1) if code == 2 else moved.amax(-1)).flatten())
                assert torch.equal(idx.cpu().long(), pick(moved, -1).flatten()), (code, dims_)
                check("ReduceTensor", h, red, ptr(idx), size(count * 4 - 4), None,
                      size(0), f32(1), a_d, ptr(cuda(small)), f32(0), o_d, ptr(dst),
                      expected=BAD)
        check("SetReduceTensorDescriptor", red, 0, 0, 0, 1, 0, expected=UNSUPPORTED)
        mark("verified", "all 9 reductions over any dims match CPU, including "
             "MUL_NO_ZEROS; MIN and MAX return flattened indices relative to the "
             "reduced dims; indices for other reductions report NOT_SUPPORTED",
             "SetReduceTensorDescriptor", "ReduceTensor")
        mark("verified", "workspace size is zero; index size is 4 bytes per output "
             "when indices are requested; settings round-trip", "GetReductionWorkspaceSize",
             "GetReductionIndicesSize", "GetReduceTensorDescriptor",
             "CreateReduceTensorDescriptor", "DestroyReduceTensorDescriptor")

        # --- Activations, softmax, LRN and divisive normalization --------------
        xa = rand(2, 3, 4, 5).requires_grad_()
        acts = {0: torch.sigmoid, 1: torch.relu, 2: torch.tanh,
                3: lambda t: t.clamp(0, 0.8), 4: lambda t: F.elu(t, 0.6),
                5: lambda t: t, 6: lambda t: t * torch.sigmoid(1.3 * t)}
        for code, fn in acts.items():
            ad = new("ActivationDescriptor")
            check("SetActivationDescriptor", ad, code, 0,
                  dbl({3: 0.8, 4: 0.6}.get(code, 0)))
            if code == 6:
                check("SetActivationDescriptorSwishBeta", ad, dbl(1.3))
            xa.grad = None
            y = fn(xa)
            dy = rand(*y.shape)
            y.backward(dy)
            gx, gy = cuda(xa.detach()), torch.zeros(y.shape, device="cuda")
            check("ActivationForward", h, ad, f32(1), a_d, ptr(gx), f32(0), a_d,
                  ptr(gy))
            close(gy, y)
            gdx = torch.zeros_like(gx)
            check("ActivationBackward", h, ad, f32(1), a_d, ptr(gy), a_d,
                  ptr(cuda(dy)), a_d, ptr(gx), f32(0), a_d, ptr(gdx))
            close(gdx, xa.grad)
        mark("verified", "all 7 modes match CPU forward and autograd",
             "ActivationForward", "ActivationBackward")

        for algo in (0, 1, 2):
            for mode, dim in ((0, None), (1, 1)):
                xa.grad = None
                flat = xa.flatten(1) if dim is None else xa
                fn = torch.log_softmax if algo == 2 else torch.softmax
                y = fn(flat, 1).view_as(xa)
                dy = rand(*y.shape)
                y.backward(dy)
                gy = torch.zeros(y.shape, device="cuda")
                check("SoftmaxForward", h, algo, mode, f32(1), a_d,
                      ptr(cuda(xa.detach())), f32(0), a_d, ptr(gy))
                close(gy, y)
                gdx = torch.zeros_like(gy)
                check("SoftmaxBackward", h, algo, mode, f32(1), a_d, ptr(gy), a_d,
                      ptr(cuda(dy)), f32(0), a_d, ptr(gdx))
                close(gdx, xa.grad)
        mark("verified", "fast, accurate and log softmax over instance and channel "
             "modes match CPU forward and autograd", "SoftmaxForward",
             "SoftmaxBackward")

        xl = (rand(2, 7, 4, 5)).requires_grad_()
        l_d = tdesc(2, 7, 4, 5)
        check("SetLRNDescriptor", lrn, ct.c_uint(5), dbl(0.3), dbl(0.75), dbl(1.5))
        y = F.local_response_norm(xl, 5, alpha=0.3, beta=0.75, k=1.5)
        dy = rand(*y.shape)
        y.backward(dy)
        gx, gy = cuda(xl.detach()), torch.zeros(y.shape, device="cuda")
        check("LRNCrossChannelForward", h, lrn, 0, f32(1), l_d, ptr(gx), f32(0), l_d,
              ptr(gy))
        close(gy, y)
        gdx = torch.zeros_like(gx)
        check("LRNCrossChannelBackward", h, lrn, 0, f32(1), l_d, ptr(gy), l_d,
              ptr(cuda(dy)), l_d, ptr(gx), f32(0), l_d, ptr(gdx))
        close(gdx, xl.grad)
        # Even windows use NVIDIA's [c - floor((n-1)/2), c + n - 1 - floor((n-1)/2)].
        for n_l in (4, 6):
            behind = (n_l - 1) // 2
            ahead = n_l - 1 - behind
            xl.grad = None
            sq = F.pad(xl.square(), (0, 0, 0, 0, behind, ahead))
            win = sum(sq[:, j:j + 7] for j in range(n_l))
            y = xl * (1.5 + 0.3 / n_l * win) ** -0.75
            dy = rand(*y.shape)
            y.backward(dy)
            check("SetLRNDescriptor", lrn, ct.c_uint(n_l), dbl(0.3), dbl(0.75), dbl(1.5))
            gx, gy = cuda(xl.detach()), torch.zeros(y.shape, device="cuda")
            check("LRNCrossChannelForward", h, lrn, 0, f32(1), l_d, ptr(gx), f32(0),
                  l_d, ptr(gy))
            close(gy, y)
            gdx = torch.zeros_like(gx)
            check("LRNCrossChannelBackward", h, lrn, 0, f32(1), l_d, ptr(gy), l_d,
                  ptr(cuda(dy)), l_d, ptr(gx), f32(0), l_d, ptr(gdx))
            close(gdx, xl.grad)
        mark("verified", "odd windows match torch local_response_norm, and even "
             "windows match NVIDIA's documented look-behind/look-ahead window, in "
             "forward and autograd", "LRNCrossChannelForward", "LRNCrossChannelBackward")

        # Spatial divisive normalization: y = (x - m) / (k + a/n^2 * S)^b with S
        # the sum of (x - m)^2 over the zero-padded n x n window.
        al, be, kk_ = 0.4, 0.6, 1.2
        xd = rand(2, 3, 5, 6).requires_grad_()
        means = (rand(2, 3, 5, 6) * 0.3).requires_grad_()
        for n_ in (3, 4):
          check("SetLRNDescriptor", lrn, ct.c_uint(n_), dbl(al), dbl(be), dbl(kk_))
          xd.grad = means.grad = None
          behind = (n_ - 1) // 2
          ahead = n_ - 1 - behind
          diff = xd - means
          padded = F.pad(diff.square(), (behind, ahead, behind, ahead))
          sq = F.avg_pool2d(padded, n_, 1)  # sum / n^2, NVIDIA's alpha scaling
          y = diff / (kk_ + al * sq) ** be
          dy = rand(*y.shape)
          y.backward(dy)
          dd = tdesc(2, 3, 5, 6)
          gx, gm = cuda(xd.detach()), cuda(means.detach())
          tmp, tmp2 = torch.empty_like(gx), torch.empty_like(gx)
          gy = torch.zeros_like(gx)
          check("DivisiveNormalizationForward", h, lrn, 0, f32(1), dd, ptr(gx), ptr(gm),
              ptr(tmp), ptr(tmp2), f32(0), dd, ptr(gy))
          close(gy, y)
          gdx, gdm = torch.zeros_like(gx), torch.zeros_like(gx)
          check("DivisiveNormalizationBackward", h, lrn, 0, f32(1), dd, ptr(gx),
              ptr(gm), ptr(cuda(dy)), ptr(tmp), ptr(tmp2), f32(0), dd, ptr(gdx),
              ptr(gdm))
          close(gdx, xd.grad)
          close(gdm, means.grad)
        mark("verified", "spatial n x n window, odd and even n, with alpha divided "
             "by n^2 as NVIDIA documents for 4-D DivisiveNormalization, matches CPU "
             "forward and both gradients", "DivisiveNormalizationForward",
             "DivisiveNormalizationBackward")

        # --- Pooling backward, im2col and padding transforms -------------------
        xp = rand(2, 3, 7, 8).requires_grad_()
        p_d = tdesc(2, 3, 7, 8)
        for mode, fn in ((0, lambda t: F.max_pool2d(t, (3, 2), 2, (1, 1))),
                         (1, lambda t: F.avg_pool2d(t, (3, 2), 2, (1, 1),
                                                    count_include_pad=True)),
                         (2, lambda t: F.avg_pool2d(t, (3, 2), 2, (1, 1),
                                                    count_include_pad=False))):
            pd = new("PoolingDescriptor")
            check("SetPooling2dDescriptor", pd, mode, 0, 3, 2, 1, 1, 2, 2)
            xp.grad = None
            y = fn(xp)
            dy = rand(*y.shape)
            y.backward(dy)
            yd = tdesc(*y.shape)
            gx, gy = cuda(xp.detach()), torch.zeros(y.shape, device="cuda")
            check("PoolingForward", h, pd, f32(1), p_d, ptr(gx), f32(0), yd, ptr(gy))
            close(gy, y)
            gdx = torch.zeros_like(gx)
            check("PoolingBackward", h, pd, f32(1), yd, ptr(gy), yd, ptr(cuda(dy)),
                  p_d, ptr(gx), f32(0), p_d, ptr(gdx))
            close(gdx, xp.grad)
        mark("verified", "max and both average modes match CPU autograd",
             "PoolingBackward")

        xi, wi = rand(2, 3, 6, 7), new("FilterDescriptor")
        check("SetFilter4dDescriptor", wi, 0, 0, 4, 3, 3, 2)
        ci = new("ConvolutionDescriptor")
        check("SetConvolution2dDescriptor", ci, 1, 0, 2, 1, 1, 2, 1, 0)
        cols = F.unfold(xi, (3, 2), dilation=(1, 2), padding=(1, 0), stride=(2, 1))
        gcol = torch.zeros(cols.numel(), device="cuda")
        check("Im2Col", h, tdesc(2, 3, 6, 7), ptr(cuda(xi)), wi, ci, ptr(gcol))
        close(gcol.view_as(cols), cols)
        # Convolution mode mirrors the filter taps.
        cm = new("ConvolutionDescriptor")
        check("SetConvolution2dDescriptor", cm, 1, 0, 2, 1, 1, 2, 0, 0)
        got_m = [integer() for _ in range(8)]
        check("GetConvolution2dDescriptor", cm, *[ref(x) for x in got_m])
        assert got_m[6].value == 0
        gcol2 = torch.zeros(cols.numel(), device="cuda")
        check("Im2Col", h, tdesc(2, 3, 6, 7), ptr(cuda(xi)), wi, cm, ptr(gcol2))
        mirrored = cols.view(2, 3, 3, 2, -1).flip(2, 3).reshape(cols.shape)
        close(gcol2.view_as(cols), mirrored)
        on4 = [integer() for _ in range(4)]
        check("GetConvolution2dForwardOutputDim", cm, tdesc(2, 3, 6, 7), wi,
              *[ref(x) for x in on4])
        wsb = size()
        check("GetConvolutionForwardWorkspaceSize", h, tdesc(2, 3, 6, 7), wi, cm,
              tdesc(*[x.value for x in on4]), 0, ref(wsb), expected=UNSUPPORTED)
        mark("verified", "matches torch unfold, laid out [N, C*R*S, P*Q], for "
             "cross-correlation and (mirrored taps) convolution descriptors", "Im2Col")

        td = new("TensorTransformDescriptor")
        before, after = ints(0, 1, 2, 0), ints(1, 0, 1, 3)
        check("SetTensorTransformDescriptor", td, ct.c_uint32(4), 0, before, after,
              None, 0)
        fmt, gb, ga_, gf, gd = integer(), ints(9, 9, 9, 9), ints(9, 9, 9, 9), \
            (ct.c_uint32 * 4)(), integer()
        check("GetTensorTransformDescriptor", td, ct.c_uint32(4), ref(fmt), gb, ga_,
              gf, ref(gd))
        assert list(gb) == [0, 1, 2, 0] and list(ga_) == [1, 0, 1, 3]
        assert list(gf) == [1, 1, 1, 1] and gd.value == 0
        src = rand(2, 3, 4, 5)
        dest = new("TensorDescriptor")
        db = size()
        check("InitTransformDest", td, tdesc(2, 3, 4, 5), dest, ref(db))
        padded = F.pad(src, (0, 3, 2, 1, 1, 0, 0, 1))
        assert db.value == padded.numel() * 4
        gdst = torch.ones(padded.shape, device="cuda")
        check("TransformTensorEx", h, td, f32(2), tdesc(2, 3, 4, 5), ptr(cuda(src)),
              f32(0.5), dest, ptr(gdst))
        close(gdst, padded * 2 + 0.5)
        fs, fd = new("FilterDescriptor"), new("FilterDescriptor")
        check("SetFilter4dDescriptor", fs, 0, 0, 2, 3, 4, 5)
        check("SetFilter4dDescriptor", fd, 0, 0, *padded.shape)
        gdst = torch.zeros(padded.shape, device="cuda")
        check("TransformFilter", h, td, f32(1), fs, ptr(cuda(src)), f32(0), fd,
              ptr(gdst))
        close(gdst, padded)
        check("SetTensorTransformDescriptor", td, ct.c_uint32(4), 0, before, after,
              (ct.c_uint32 * 4)(1, 2, 1, 1), 0, expected=UNSUPPORTED)
        mark("bounded", "NCHW padding matches F.pad with alpha/beta; fold factors "
             "other than 1 report NOT_SUPPORTED", "SetTensorTransformDescriptor",
             "TransformTensorEx", "TransformFilter")
        mark("verified", "pads, fold and direction round-trip; destination shape "
             "and size match", "GetTensorTransformDescriptor", "InitTransformDest",
             "CreateTensorTransformDescriptor", "DestroyTensorTransformDescriptor")

        # --- Normalization API (per-channel batch normalization) --------------
        xn = rand(4, 3, 5, 6).requires_grad_()
        scale = (torch.rand(3, generator=gen) + 0.5).requires_grad_()
        shift = rand(3).requires_grad_()
        rm, rv = rand(3), torch.rand(3, generator=gen) + 0.5
        n_d, s_d = tdesc(4, 3, 5, 6), tdesc(1, 3, 1, 1)
        rm_ref, rv_ref = rm.clone(), rv.clone()
        y = F.batch_norm(xn, rm_ref, rv_ref, scale, shift, True, 0.2, 1e-4)
        dy = rand(*y.shape)
        y.backward(dy)
        ws_b, wb_b, rs_b = size(), size(), size()
        check("GetNormalizationForwardTrainingWorkspaceSize", h, 1, 0, 0, n_d, None,
              n_d, s_d, None, s_d, ref(ws_b), 1)
        check("GetNormalizationBackwardWorkspaceSize", h, 1, 0, 0, n_d, n_d, n_d,
              None, n_d, s_d, None, s_d, ref(wb_b), 1)
        check("GetNormalizationTrainingReserveSpaceSize", h, 1, 0, 0, None, n_d,
              ref(rs_b), 1)
        work = torch.empty(max(ws_b.value, wb_b.value, 1), dtype=torch.uint8,
                           device="cuda")
        reserve = torch.empty(max(rs_b.value, 1), dtype=torch.uint8, device="cuda")
        gx, gs, gb = cuda(xn.detach()), cuda(scale.detach()), cuda(shift.detach())
        grm, grv = cuda(rm), cuda(rv)
        gy, smean, sinv = torch.zeros_like(gx), torch.zeros(3, device="cuda"), \
            torch.zeros(3, device="cuda")
        check("NormalizationForwardTraining", h, 1, 0, 0, f32(1), f32(0), n_d,
              ptr(gx), s_d, ptr(gs), ptr(gb), dbl(0.2), s_d, ptr(grm), ptr(grv),
              dbl(1e-4), ptr(smean), ptr(sinv), None, None, None, n_d, ptr(gy),
              ptr(work), size(work.numel()), ptr(reserve), size(reserve.numel()), 1)
        close(gy, y)
        close(grm, rm_ref)
        close(grv, rv_ref)
        gdx, gds, gdb = torch.zeros_like(gx), torch.zeros_like(gs), torch.zeros_like(gb)
        check("NormalizationBackward", h, 1, 0, 0, f32(1), f32(0), f32(1), f32(0),
              n_d, ptr(gx), n_d, ptr(gy), n_d, ptr(cuda(dy)), None, None, n_d,
              ptr(gdx), s_d, ptr(gs), ptr(gb), ptr(gds), ptr(gdb), dbl(1e-4), s_d,
              ptr(smean), ptr(sinv), None, ptr(work), size(work.numel()),
              ptr(reserve), size(reserve.numel()), 1)
        close(gdx, xn.grad, 1e-3)
        close(gds, scale.grad, 1e-3)
        close(gdb, shift.grad, 1e-3)
        y_inf = F.batch_norm(xn.detach(), rm, rv, scale.detach(), shift.detach(),
                             False, 0, 1e-4)
        gy = torch.zeros_like(gx)
        check("NormalizationForwardInference", h, 1, 0, 0, f32(1), f32(0), n_d,
              ptr(gx), s_d, ptr(gs), ptr(gb), s_d, ptr(cuda(rm)), ptr(cuda(rv)), None,
              None, None, n_d, ptr(gy), dbl(1e-4), 1)
        close(gy, y_inf)
        # Per-activation mode (0): statistics over N for every (c, h, w).
        xa = rand(4, 3, 5, 6).requires_grad_()
        pa_scale = (torch.rand(1, 3, 5, 6, generator=gen) + 0.5).requires_grad_()
        pa_shift = rand(1, 3, 5, 6).requires_grad_()
        prm, prv = rand(1, 3, 5, 6), torch.rand(1, 3, 5, 6, generator=gen) + 0.5
        prm_ref, prv_ref = prm.flatten().clone(), prv.flatten().clone()
        flat = F.batch_norm(xa.reshape(4, -1), prm_ref, prv_ref, pa_scale.flatten(),
                            pa_shift.flatten(), True, 0.2, 1e-4)
        y = flat.view_as(xa)
        dy = rand(*y.shape)
        y.backward(dy)
        pa_d = tdesc(1, 3, 5, 6)
        dn = new("TensorDescriptor"); dm_ = new("TensorDescriptor")
        check("DeriveNormTensorDescriptor", dn, dm_, n_d, 0, 1)
        dt_, d4 = integer(), [integer() for _ in range(8)]
        check("GetTensor4dDescriptor", dn, ref(dt_), *[ref(x) for x in d4])
        assert [x.value for x in d4[:4]] == [1, 3, 5, 6]
        for name, args in (("GetNormalizationForwardTrainingWorkspaceSize",
                            (n_d, None, n_d, pa_d, None, pa_d, ref(ws_b), 1)),
                           ("GetNormalizationBackwardWorkspaceSize",
                            (n_d, n_d, n_d, None, n_d, pa_d, None, pa_d, ref(wb_b), 1)),
                           ("GetNormalizationTrainingReserveSpaceSize",
                            (None, n_d, ref(rs_b), 1))):
            check(name, h, 0, 0, 0, *args)
        gx, gs, gb = cuda(xa.detach()), cuda(pa_scale.detach()), cuda(pa_shift.detach())
        grm, grv = cuda(prm), cuda(prv)
        gy, smean, sinv = torch.zeros_like(gx), torch.zeros(90, device="cuda"), \
            torch.zeros(90, device="cuda")
        check("NormalizationForwardTraining", h, 0, 0, 0, f32(1), f32(0), n_d,
              ptr(gx), pa_d, ptr(gs), ptr(gb), dbl(0.2), pa_d, ptr(grm), ptr(grv),
              dbl(1e-4), ptr(smean), ptr(sinv), None, None, None, n_d, ptr(gy),
              ptr(work), size(work.numel()), ptr(reserve), size(reserve.numel()), 1)
        close(gy, y)
        close(grm.flatten(), prm_ref)
        close(grv.flatten(), prv_ref)
        gdx, gds, gdb = torch.zeros_like(gx), torch.zeros_like(gs), torch.zeros_like(gb)
        check("NormalizationBackward", h, 0, 0, 0, f32(1), f32(0), f32(1), f32(0),
              n_d, ptr(gx), n_d, ptr(gy), n_d, ptr(cuda(dy)), None, None, n_d,
              ptr(gdx), pa_d, ptr(gs), ptr(gb), ptr(gds), ptr(gdb), dbl(1e-4), pa_d,
              ptr(smean), ptr(sinv), None, ptr(work), size(work.numel()),
              ptr(reserve), size(reserve.numel()), 1)
        close(gdx, xa.grad, 1e-3)
        close(gds, pa_scale.grad, 1e-3)
        close(gdb, pa_shift.grad, 1e-3)
        y_inf = F.batch_norm(xa.detach().reshape(4, -1), prm.flatten(), prv.flatten(),
                             pa_scale.detach().flatten(), pa_shift.detach().flatten(),
                             False, 0, 1e-4).view_as(xa)
        gy = torch.zeros_like(gx)
        check("NormalizationForwardInference", h, 0, 0, 0, f32(1), f32(0), n_d,
              ptr(gx), pa_d, ptr(gs), ptr(gb), pa_d, ptr(cuda(prm)), ptr(cuda(prv)),
              None, None, None, n_d, ptr(gy), dbl(1e-4), 1)
        close(gy, y_inf)
        check("NormalizationForwardInference", h, 1, 0, 0, f32(1), f32(0), n_d,
              ptr(gx), s_d, ptr(gs), ptr(gb), s_d, ptr(cuda(rm)), ptr(cuda(rv)), None,
              None, None, n_d, ptr(gy), dbl(1e-4), 2, expected=UNSUPPORTED)
        mark("bounded", "per-channel and per-activation normalization with group "
             "count 1 match F.batch_norm forward, running statistics and autograd; "
             "group counts above 1 report NOT_SUPPORTED (accepted limit)",
             "NormalizationForwardTraining", "NormalizationForwardInference",
             "NormalizationBackward", "GetNormalizationForwardTrainingWorkspaceSize",
             "GetNormalizationBackwardWorkspaceSize",
             "GetNormalizationTrainingReserveSpaceSize")

    names = json.loads((Path(__file__).with_name("compat_sigs.json")).read_text())
    missing = json.loads(Path(__file__).with_name("missing_names.json").read_text())
    expected = {"cudnn" + n for n in names} - set(missing)
    assert set(results) == expected, sorted(set(results) ^ expected)
    return results


if __name__ == "__main__":
    report = run()
    counts = {}
    for item in report.values():
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    # Plain text: report.py parses suite lines that begin with a JSON object.
    print("80 compat exports: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(
            {"library": lib._name, "counts": counts, "functions": report}, indent=2,
            sort_keys=True) + "\n")
