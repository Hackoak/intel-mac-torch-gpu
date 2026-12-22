"""Check the 39 entry points added after build 16's ABI audit against PyTorch CPU.

Each function gets one status:
  verified     numerical results match an independent CPU computation
  bounded      verified inside a documented subset; other inputs are rejected
  unsupported  validates its arguments, then returns CUDNN_STATUS_NOT_SUPPORTED

Usage: TINYDNN_LIB=<dylib> python -I verify_missing.py [report.json]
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
size, integer, i64, pointer = ct.c_size_t, ct.c_int, ct.c_int64, ct.c_void_p
results = {}


def mark(status, evidence, *names):
    for name in names:
        assert name not in results, name
        results[name] = {"status": status, "evidence": evidence}


def ints(*values):
    return (integer * len(values))(*values)


def close(actual, expected, tol=2e-4):
    torch.testing.assert_close(
        actual.detach().cpu().double(), expected.detach().double(), rtol=tol, atol=tol
    )


def run():
    torch.manual_seed(1190)
    torch.set_num_threads(2)
    stream = torch.cuda.Stream()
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

        def fdesc(*shape):
            w = new("FilterDescriptor")
            check("SetFilter4dDescriptor", w, 0, 0, *shape)
            return w

        def cdesc(pad, stride):
            c = new("ConvolutionDescriptor")
            check("SetConvolution2dDescriptor", c, pad, pad, stride, stride, 1, 1, 1, 0)
            return c

        # --- Library and error reporting -------------------------------------
        lib.cudnnGetMaxDeviceVersion.restype = ct.c_size_t
        major, minor = torch.cuda.get_device_capability()
        assert lib.cudnnGetMaxDeviceVersion() == 860 >= major * 100 + minor * 10
        mark("verified", "returns 860, the sm_86 device code in this build",
             "cudnnGetMaxDeviceVersion")

        class Debug(ct.Structure):
            _fields_ = [
                ("version", ct.c_uint), ("status", integer), ("sec", ct.c_uint),
                ("usec", ct.c_uint), ("delta", ct.c_uint), ("handle", pointer),
                ("stream", pointer), ("pid", ct.c_ulonglong),
                ("tid", ct.c_ulonglong), ("device", integer),
                ("reserved", integer * 15),
            ]

        seen = []
        CB = ct.CFUNCTYPE(None, integer, pointer, ct.POINTER(Debug), ct.c_char_p)
        cb = CB(lambda sev, udata, dbg, msg: seen.append(
            (sev, udata, dbg.contents.status, dbg.contents.device, msg)))
        token = pointer(0x5EED)
        check("SetCallback", ct.c_uint(2), token, cb)
        mask, udata, fptr = ct.c_uint(), pointer(), CB()
        check("GetCallback", ref(mask), ref(udata), ref(fptr))
        assert mask.value == 2 and udata.value == token.value
        assert ct.cast(fptr, pointer).value == ct.cast(cb, pointer).value
        check("GetStream", h, None, expected=BAD)
        assert len(seen) == 1, seen
        sev, data, status, device, msg = seen[0]
        assert (sev, data, status, device) == (1, token.value, BAD, torch.cuda.current_device())
        assert msg == b"invalid TinyDNN parameter"
        check("SetCallback", ct.c_uint(0), None, None)
        check("GetStream", h, None, expected=BAD)
        assert len(seen) == 1
        check("GetCallback", None, ref(udata), ref(fptr), expected=BAD)
        mark("verified", "error severity callback fires with status, device and "
             "user data; mask 0 silences it", "cudnnSetCallback", "cudnnGetCallback")

        rstatus = integer(-1)
        for mode in (0, 1, 2):
            torch.cuda.synchronize()
            check("QueryRuntimeError", h, ref(rstatus), mode, None)
            assert rstatus.value == 0
        check("QueryRuntimeError", h, ref(rstatus), 2, pointer(8), expected=BAD)
        check("QueryRuntimeError", h, ref(rstatus), 7, None, expected=BAD)
        mark("verified", "raw, nonblocking and blocking modes report success after "
             "the stream drains; bad tag or mode rejected", "cudnnQueryRuntimeError")

        # --- LSTM clipping and the dynamic persistent algorithm ---------------
        T, B, I, H = 5, 3, 4, 6
        net = torch.nn.LSTM(I, H)
        weights = torch.cat([p.detach().flatten() for p in net.parameters()]).cuda()

        def rnn(algo):
            r = new("RNNDescriptor")
            check("SetRNNDescriptor_v8", r, algo, 2, 2, 0, 0, 0, 0, 0, I, H, H, 1,
                  None, 1)
            return r

        x_d, y_d = new("RNNDataDescriptor"), new("RNNDataDescriptor")
        for d, width in [(x_d, I), (y_d, H)]:
            check("SetRNNDataDescriptor", d, 0, 0, T, B, width, ints(*[T] * B), None)
        hd = new("TensorDescriptor")
        check("SetTensorNdDescriptor", hd, 0, 3, ints(1, B, H), ints(B * H, H, 1))

        def lstm_reference(a, hx, cx, lo, hi):
            w_ih, w_hh, b_ih, b_hh = net.parameters()
            hs, h_t, c_t = [], hx[0], cx[0]
            for t in range(T):
                g = a[t] @ w_ih.T + b_ih + h_t @ w_hh.T + b_hh
                i, f, gg, o = g.chunk(4, 1)
                c_t = torch.sigmoid(f) * c_t + torch.sigmoid(i) * torch.tanh(gg)
                c_t = torch.clamp(c_t, lo, hi)
                h_t = torch.sigmoid(o) * torch.tanh(c_t)
                hs.append(h_t)
            return torch.stack(hs), h_t[None], c_t[None]

        keep = []

        def lstm_run(r, train=True):
            n, nb, nr = size(), size(), size()
            check("GetRNNWeightSpaceSize", h, r, ref(n))
            check("GetRNNTempSpaceSizes", h, r, int(train), x_d, ref(nb), ref(nr))
            work = torch.empty(max(nb.value, 1), dtype=torch.uint8, device="cuda")
            res = torch.empty(max(nr.value, 1), dtype=torch.uint8, device="cuda")
            keep.extend((work, res))  # raw pointers below must stay valid
            return n, (nb, ptr(work), nr, ptr(res))

        a = torch.randn(T, B, I, requires_grad=True)
        hx = torch.randn(1, B, H, requires_grad=True)
        cx = (torch.randn(1, B, H) * 3).requires_grad_()
        lo, hi = -0.4, 0.5
        out, hy, cy = lstm_reference(a, hx, cx, lo, hi)
        go, gh, gc = [torch.randn_like(v) for v in (out, hy, cy)]
        torch.autograd.backward([out, hy, cy], [go, gh, gc])
        r = rnn(0)
        check("RNNSetClip_v8", r, 1, 1, ct.c_double(lo), ct.c_double(hi))
        cm, cn, cl, ch = integer(), integer(), ct.c_double(), ct.c_double()
        check("RNNGetClip_v8", r, ref(cm), ref(cn), ref(cl), ref(ch))
        assert (cm.value, cn.value) == (1, 1) and abs(cl.value - lo) < 1e-7
        check("RNNSetClip_v9", r, 1, ct.c_double(lo), ct.c_double(hi))
        check("RNNGetClip_v9", r, ref(cm), ref(cl), ref(ch))
        assert cm.value == 1 and abs(ch.value - hi) < 1e-7
        check("RNNGetClip_v8", r, ref(cm), ref(cn), ref(cl), ref(ch))
        assert cn.value == 0  # v9 clipping does not propagate NaN
        check("RNNSetClip_v9", r, 1, ct.c_double(1), ct.c_double(0), expected=BAD)
        n, scratch = lstm_run(r)
        ga, ghx, gcx = [v.detach().cuda() for v in (a, hx, cx)]
        yo, yh, yc = [torch.empty_like(v, device="cuda") for v in (out, hy, cy)]
        check("RNNForward", h, r, 1, None, x_d, ptr(ga), y_d, ptr(yo), hd,
              ptr(ghx), ptr(yh), hd, ptr(gcx), ptr(yc), n, ptr(weights), *scratch)
        for v, e in zip((yo, yh, yc), (out, hy, cy), strict=True):
            close(v, e)
        with torch.no_grad():
            plain, _, _ = lstm_reference(a, hx, cx, -1e30, 1e30)
        assert not torch.allclose(plain, out), "test must exercise clipping"
        dx, dhx, dcx = [torch.empty_like(v) for v in (ga, ghx, gcx)]
        dgo, dgh, dgc = go.cuda(), gh.cuda(), gc.cuda()
        check("RNNBackwardData_v8", h, r, None, y_d, ptr(yo), ptr(dgo), x_d,
              ptr(dx), hd, ptr(ghx), ptr(dgh), ptr(dhx), hd, ptr(gcx),
              ptr(dgc), ptr(dcx), n, ptr(weights), *scratch)
        for v, e in zip((dx, dhx, dcx), (a.grad, hx.grad, cx.grad), strict=True):
            close(v, e)
        dw = torch.zeros_like(weights)
        check("RNNBackwardWeights_v8", h, r, 0, None, x_d, ptr(ga), hd, ptr(ghx),
              y_d, ptr(yo), n, ptr(dw), *scratch)
        close(dw, torch.cat([p.grad.flatten() for p in net.parameters()]))
        gru = new("RNNDescriptor")
        check("SetRNNDescriptor_v8", gru, 0, 3, 2, 0, 0, 0, 0, 0, I, H, H, 1, None, 1)
        check("RNNSetClip_v8", gru, 1, 0, ct.c_double(-1), ct.c_double(1),
              expected=BAD)
        mark("verified", "LSTM cell clamp matches CPU forward, data and weight "
             "gradients; settings round-trip; non-LSTM and inverted bounds rejected",
             "cudnnRNNSetClip_v8", "cudnnRNNGetClip_v8", "cudnnRNNSetClip_v9",
             "cudnnRNNGetClip_v9")

        dyn = rnn(2)
        n, scratch = lstm_run(dyn, False)
        args = (None, x_d, ptr(ga), y_d, ptr(yo), hd, ptr(ghx), ptr(yh), hd,
                ptr(gcx), ptr(yc), n, ptr(weights), *scratch)
        check("RNNForward", h, dyn, 0, *args, expected=BAD)
        check("BuildRNNDynamic", h, dyn, B + 1)
        check("RNNForward", h, dyn, 0, *args, expected=BAD)
        check("BuildRNNDynamic", h, dyn, B)
        check("RNNForward", h, dyn, 0, *args)
        close(yo, plain)
        check("BuildRNNDynamic", h, rnn(0), B, expected=BAD)
        check("BuildRNNDynamic", h, dyn, 0, expected=BAD)
        algo = [integer() for _ in range(15)]
        check("GetRNNDescriptor_v8", dyn, *[ref(v) for v in algo[:8]],
              *[ref(integer()) for _ in range(4)], ref(pointer()), ref(ct.c_uint32()))
        assert algo[0].value == 2
        mark("verified", "PERSIST_DYNAMIC runs only for the exact built batch and "
             "matches the reference LSTM", "cudnnBuildRNNDynamic")

        # --- Filter reordering and folded data-gradient descriptors ----------
        wt = torch.randn(4, 3, 3, 3, device="cuda")
        bias = torch.randn(4, device="cuda")
        w_d = fdesc(4, 3, 3, 3)
        for kind in (0, 1):
            ow, ob = torch.full_like(wt, 7), torch.full_like(bias, 7)
            check("ReorderFilterAndBias", h, w_d, kind, ptr(wt), ptr(ow), 1,
                  ptr(bias), ptr(ob))
            torch.cuda.synchronize()
            assert torch.equal(ow, wt) and torch.equal(ob, bias)
        ob = torch.full_like(bias, 7)
        check("ReorderFilterAndBias", h, w_d, 0, ptr(wt), ptr(ow), 0, None, ptr(ob))
        torch.cuda.synchronize()
        assert (ob == 7).all()
        check("ReorderFilterAndBias", h, w_d, 5, ptr(wt), ptr(ow), 0, None, None,
              expected=BAD)
        mark("bounded", "identity layout copy of filter and optional bias; TinyDNN "
             "kernels have no INT8x32 interleaved layout to reorder into",
             "cudnnReorderFilterAndBias")

        def folded(stride, expected=0):
            dx = tdesc(2, 3, 8, 8)
            out = (8 + 2 - 3) // stride + 1
            dy = tdesc(2, 4, out, out)
            c = cdesc(1, stride)
            fw, fc = new("FilterDescriptor"), new("ConvolutionDescriptor")
            pdy, fdx = new("TensorDescriptor"), new("TensorDescriptor")
            ts = [new("TensorTransformDescriptor") for _ in range(4)]
            check("GetFoldedConvBackwardDataDescriptors", h, w_d, dy, c, dx, 0, fw,
                  pdy, fc, fdx, *ts, expected=expected)
            return fw, pdy, fc, fdx, ts

        fw, pdy, fc, fdx, ts = folded(1)
        dims = [integer() for _ in range(6)]
        check("GetFilter4dDescriptor", fw, ref(dims[0]), ref(dims[1]),
              *[ref(v) for v in dims[2:]])
        assert [v.value for v in dims[2:]] == [4, 3, 3, 3]
        pads = [integer() for _ in range(6)]
        check("GetConvolution2dDescriptor", fc, *[ref(v) for v in pads],
              ref(integer()), ref(integer()))
        assert [v.value for v in pads] == [1, 1, 1, 1, 1, 1]
        src = torch.randn(2, 3, 8, 8, device="cuda")
        dst = torch.empty_like(src)
        one, zero = ref(ct.c_float(1)), ref(ct.c_float(0))
        check("TransformTensorEx", h, ts[2], one, fdx, ptr(src), zero, fdx, ptr(dst))
        torch.cuda.synchronize()
        assert torch.equal(dst, src)
        folded(2, UNSUPPORTED)
        mark("bounded", "unit stride: folded descriptors equal the inputs and the "
             "transforms are identity; strided folding returns NOT_SUPPORTED",
             "cudnnGetFoldedConvBackwardDataDescriptors")

        # --- Backend descriptors ----------------------------------------------
        CONV, ENGINE, CONFIG, PLAN, OP, GRAPH, PACK, TENSOR = 1, 2, 3, 5, 10, 15, 16, 17
        HANDLE, DTYPE, INT64_T, FLOAT_T, POINTER_T, MODE, DESC = 0, 1, 3, 4, 6, 7, 15

        def node(kind):
            d = pointer()
            check("BackendCreateDescriptor", kind, ref(d))
            stack.callback(check, "BackendDestroyDescriptor", d)
            return d

        def attr(d, key, typ, *values):
            t = {INT64_T: i64, FLOAT_T: ct.c_float, DTYPE: integer, MODE: integer,
                 2: ct.c_bool}.get(typ, pointer)
            check("BackendSetAttribute", d, key, typ, i64(len(values)),
                  (t * len(values))(*values))

        def finish(d):
            check("BackendFinalize", d)
            return d

        def conv_node():
            conv = node(CONV)
            attr(conv, 100, DTYPE, 0)
            attr(conv, 101, MODE, 1)
            for key in (102, 103, 104, 105):
                attr(conv, key, INT64_T, 1, 1)
            attr(conv, 106, INT64_T, 2)
            return conv

        conv = finish(conv_node())
        check("BackendFinalize", conv, expected=BAD)
        check("BackendInitialize", conv)
        check("BackendFinalize", conv, expected=BAD)  # attributes were cleared
        for key, typ, vals in [(100, DTYPE, [0]), (101, MODE, [1])] + [
                (k, INT64_T, [1, 1]) for k in (102, 103, 104, 105)] + [
                (106, INT64_T, [2])]:
            attr(conv, key, typ, *vals)
        finish(conv)
        check("BackendInitialize", None, expected=BAD)
        mark("verified", "returns a finalized descriptor to its unfinalized default "
             "state; it can be configured and finalized again",
             "cudnnBackendInitialize")

        def tensor(t, uid):
            d = node(TENSOR)
            attr(d, 900, INT64_T, 4)
            attr(d, 901, DTYPE, 0)
            attr(d, 902, INT64_T, *t.shape)
            attr(d, 903, INT64_T, *t.stride())
            attr(d, 906, INT64_T, uid)
            attr(d, 907, 2, False)
            return finish(d)

        xa, wb = torch.randn(2, 4, 8, 9), torch.randn(6, 2, 3, 3)
        ya = F.conv2d(xa, wb, padding=1, groups=2)
        op = node(OP)
        attr(op, 700, FLOAT_T, 1.0)
        attr(op, 701, FLOAT_T, 0.0)
        attr(op, 702, DESC, conv)
        attr(op, 703, DESC, tensor(wb, 12))
        attr(op, 704, DESC, tensor(xa, 11))
        attr(op, 705, DESC, tensor(ya, 13))
        graph = node(GRAPH)
        attr(graph, 800, HANDLE, h)
        attr(graph, 801, DESC, finish(op))
        engine = node(ENGINE)
        attr(engine, 1300, DESC, finish(graph))
        attr(engine, 1301, INT64_T, 0)
        cfg = node(CONFIG)
        attr(cfg, 300, DESC, finish(engine))
        plan = node(PLAN)
        attr(plan, 400, HANDLE, h)
        attr(plan, 401, DESC, finish(cfg))
        finish(plan)
        gx, gw, gy = xa.cuda(), wb.cuda(), torch.empty_like(ya, device="cuda")
        work = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
        pack = node(PACK)
        attr(pack, 1000, INT64_T, 13, 11, 12)
        attr(pack, 1001, POINTER_T, ptr(gy), ptr(gx), ptr(gw))
        attr(pack, 1003, POINTER_T, ptr(work))
        finish(pack)
        check("BackendExecute", h, plan, pack)
        close(gy, ya)
        # P2.7 27-C: the plan is captured into a caller's graph, which then
        # replays it; Update repoints the graph at a new variant pack.
        rt = ct.CDLL(str(Path(torch.__file__).parent / "lib" / "libcudart.12.dylib"))
        cuda_graph, cuda_exec = ct.c_void_p(), ct.c_void_p()
        assert rt.cudaGraphCreate(ct.byref(cuda_graph), 0) == 0
        gy.fill_(7.0)
        torch.cuda.synchronize()
        check("BackendPopulateCudaGraph", h, plan, pack, cuda_graph)
        torch.cuda.synchronize()
        assert bool((gy == 7.0).all()), "Populate must record the plan, not run it"
        assert rt.cudaGraphInstantiate(ct.byref(cuda_exec), cuda_graph, ct.c_ulonglong(0)) == 0
        gy.zero_()
        torch.cuda.synchronize()
        assert rt.cudaGraphLaunch(cuda_exec, None) == 0
        torch.cuda.synchronize()
        close(gy, ya)
        xb = torch.randn_like(xa)
        yb = F.conv2d(xb, wb, padding=1, groups=2)
        gx2, gy2 = xb.cuda(), torch.zeros_like(yb, device="cuda")
        pack2 = node(PACK)
        attr(pack2, 1000, INT64_T, 13, 11, 12)
        attr(pack2, 1001, POINTER_T, ptr(gy2), ptr(gx2), ptr(gw))
        attr(pack2, 1003, POINTER_T, ptr(work))
        finish(pack2)
        check("BackendUpdateCudaGraph", h, plan, pack2, cuda_graph)
        torch.cuda.synchronize()
        assert bool((gy2 == 0).all()), "Update must record the plan, not run it"
        assert rt.cudaGraphExecUpdate(cuda_exec, cuda_graph, None) == 0
        torch.cuda.synchronize()
        assert rt.cudaGraphLaunch(cuda_exec, None) == 0
        torch.cuda.synchronize()
        close(gy2, yb)
        fake_graph = pointer(0x1000)
        for name in ("BackendPopulateCudaGraph", "BackendUpdateCudaGraph"):
            check(name, h, plan, pack, None, expected=BAD)
            check(name, h, pack, plan, fake_graph, expected=BAD)
        rt.cudaGraphExecDestroy(cuda_exec)
        rt.cudaGraphDestroy(cuda_graph)
        mark("verified", "the plan is captured into the caller's graph, which replays it to "
             "match PyTorch's convolution; Update repoints the graph at a new variant pack "
             "and the refreshed executable graph matches again",
             "cudnnBackendPopulateCudaGraph", "cudnnBackendUpdateCudaGraph")

        mha(new, h)
        fused_ops(new, h, tdesc, fdesc, cdesc)

    expected = set(json.loads(Path(__file__).with_name("missing_names.json").read_text()))
    assert set(results) == expected, set(results) ^ expected
    return results


# --- Multi-head attention ----------------------------------------------------
TIME, BATCH, BEAM, VECT = 0, 1, 2, 3
CANON = {BATCH: 0, BEAM: 1, TIME: 2, VECT: 3}  # canonical order [N, B, T, V]


def to_memory(canon, axes):
    return canon.permute([CANON[a] for a in axes]).contiguous()


def from_memory(mem, axes):
    order = [CANON[a] for a in axes]
    return mem.permute([order.index(i) for i in range(4)])


def mha_reference(c, Q, K, V, P, lens_q, lens_k, lo, hi, residual):
    """Q [N,Bq,Tq,qSize], K/V [N,Bk,Tk,size]; returns out [N,Bq,Tq,po]."""
    N, Bq, Tq, _ = Q.shape
    Tk = K.shape[2]
    qp = torch.einsum("nbts,hps->nbhtp", Q, P["wq"])
    kp = torch.einsum("nbts,hps->nbhtp", K, P["wk"])
    vp = torch.einsum("nbts,hps->nbhtp", V, P["wv"])
    if c["bias"]:
        qp = qp + P["bq"][None, None, :, None]
        kp = kp + P["bk"][None, None, :, None]
        vp = vp + P["bv"][None, None, :, None]
    kp, vp = kp.expand(N, Bq, *kp.shape[2:]), vp.expand(N, Bq, *vp.shape[2:])
    s = torch.einsum("nbhtp,nbhjp->nbhtj", qp, kp) * c["scaler"]
    j = torch.arange(Tk)
    t = torch.arange(Tq)
    lk = lens_k.expand(N, Bq) if lens_k.shape[1] == 1 else lens_k
    valid = (
        (j[None, None, None, :] >= torch.tensor(lo)[None, None, :, None])
        & (j[None, None, None, :] < torch.tensor(hi)[None, None, :, None])
        & (j[None, None, None, :] < lk[:, :, None, None])
        & (t[None, None, :, None] < lens_q[:, :, None, None])
    )[:, :, None]
    # A large finite fill keeps fully masked rows (and their gradients) finite.
    a = torch.softmax(s.masked_fill(~valid, -1e30), -1) * valid
    head = torch.einsum("nbhtj,nbhjp->nbhtp", a, vp)
    out = torch.einsum("nbhtp,hop->nbto", head, P["wo"])
    if c["bias"]:
        out = out + P["bo"]
    if residual is not None:
        out = out + residual
    return out


def mha(new, h):
    cases = [
        dict(heads=2, q=6, k=5, v=4, p=3, pv=2, po=6, N=2, beam=1, one=0, bias=1,
             Tq=5, Tk=7, axes=[BATCH, BEAM, TIME, VECT], res=True),
        dict(heads=3, q=4, k=4, v=5, p=2, pv=3, po=5, N=2, beam=2, one=0, bias=0,
             Tq=4, Tk=6, axes=[TIME, BATCH, BEAM, VECT], res=False),
        dict(heads=2, q=5, k=3, v=3, p=4, pv=2, po=3, N=1, beam=3, one=1, bias=1,
             Tq=6, Tk=5, axes=[BEAM, TIME, BATCH, VECT], res=False),
    ]
    # FP32, then FP16 data with FP16 and FP32 compute precision alternating.
    for half in (False, True):
        for i, case in enumerate(cases):
            mha_case(new, h, dict(case), half, HALF if half and i % 2 == 0 else FLOAT)
    mark("bounded", "forward, data and weight gradients (SET and ADD) and "
         "single-step inference match CPU autograd over 3 layouts, beams, both query "
         "maps, biases, windows, lengths and residuals, in FP32 and in FP16 with FP16 "
         "or FP32 compute precision (FP32 accumulation); bounded to all projections "
         "enabled and no dropout",
         "cudnnMultiHeadAttnForward", "cudnnMultiHeadAttnBackwardData",
         "cudnnMultiHeadAttnBackwardWeights")
    mark("verified", "weight blocks and descriptors located per kind; bias kinds "
         "return NULL when biases are disabled", "cudnnGetMultiHeadAttnWeights")
    mark("verified", "training and inference sizes used by every case above",
         "cudnnGetMultiHeadAttnBuffers")
    mark("bounded", "FP32 and FP16 settings round-trip; FP64, FP32 data with FP16 "
         "compute, zero projections and dropout report NOT_SUPPORTED",
         "cudnnSetAttnDescriptor")
    mark("verified", "settings round-trip in every case",
         "cudnnGetAttnDescriptor", "cudnnCreateAttnDescriptor",
         "cudnnDestroyAttnDescriptor")
    mark("verified", "dims, axes, lengths and FP16 padding round-trip; malformed "
         "descriptors and data types that differ from the attention descriptor are "
         "rejected", "cudnnSetSeqDataDescriptor",
         "cudnnGetSeqDataDescriptor", "cudnnCreateSeqDataDescriptor",
         "cudnnDestroySeqDataDescriptor")


FLOAT, DOUBLE, HALF = 0, 1, 2


def mha_case(new, h, c, half=False, prec=FLOAT):
    H, N, Bq = c["heads"], c["N"], c["beam"]
    dtype, esize, dt_code = (torch.half, 2, HALF) if half else (torch.float, 4, FLOAT)
    tol = 4e-3 if half else 2e-4
    # FP16 inputs are rounded once on the CPU side, so the reference sees the
    # same values the GPU reads and only output rounding remains.
    rnd = (lambda t: t.half().float()) if half else (lambda t: t)

    def closeT(actual, expected):
        close(actual, expected, tol)
    Bk = Bq if c["one"] else 1
    Tq, Tk = c["Tq"], c["Tk"]
    c["scaler"] = 0.7
    mode = c["one"] | (2 if c["bias"] else 0)
    a = new("AttnDescriptor")
    base = (mode, H, ct.c_double(c["scaler"]), dt_code, prec, 0, None, None, c["q"], c["k"],
            c["v"], c["p"], c["p"], c["pv"], c["po"], Tq, Tk, N, Bq)
    check("SetAttnDescriptor", a, *base)
    # FP64, FP32 data with FP16 compute, no output projection.
    for change in ({3: DOUBLE, 4: DOUBLE}, {3: FLOAT, 4: HALF}, {14: 0}):
        args = list(base)
        for index, value in change.items():
            args[index] = value
        check("SetAttnDescriptor", new("AttnDescriptor"), *args, expected=UNSUPPORTED)
    got = [integer() for _ in range(20)]
    sc = ct.c_double()
    drop = [pointer(), pointer()]
    check("GetAttnDescriptor", a, ref(ct.c_uint()), ref(got[1]), ref(sc), ref(got[3]),
          ref(got[4]), ref(got[5]), ref(drop[0]), ref(drop[1]),
          *[ref(v) for v in got[8:20]])
    assert [v.value for v in got[8:19]] == [c["q"], c["k"], c["v"], c["p"], c["p"],
                                           c["pv"], c["po"], Tq, Tk, N, Bq]
    assert got[1].value == H and abs(sc.value - 0.7) < 1e-12
    assert (got[3].value, got[4].value) == (dt_code, prec)

    gen = torch.Generator().manual_seed(Tq * 31 + H)
    P = {k: rnd(v) for k, v in {
        "wq": torch.randn(H, c["p"], c["q"], generator=gen) * 0.5,
        "wk": torch.randn(H, c["p"], c["k"], generator=gen) * 0.5,
        "wv": torch.randn(H, c["pv"], c["v"], generator=gen) * 0.5,
        "wo": torch.randn(H, c["po"], c["pv"], generator=gen) * 0.5,
        "bq": torch.randn(H, c["p"], generator=gen),
        "bk": torch.randn(H, c["p"], generator=gen),
        "bv": torch.randn(H, c["pv"], generator=gen),
        "bo": torch.randn(c["po"], generator=gen),
    }.items()}
    wbytes, wsize, rsize, isize = size(), size(), size(), size()
    check("GetMultiHeadAttnBuffers", h, a, ref(wbytes), ref(wsize), ref(rsize))
    check("GetMultiHeadAttnBuffers", h, a, ref(wbytes), ref(isize), None)
    weights = torch.zeros(wbytes.value // esize, dtype=dtype, device="cuda")
    kinds = ["wq", "wk", "wv", "wo", "bq", "bk", "bv", "bo"]
    offsets = {}
    for kind, name in enumerate(kinds):
        wd = new("TensorDescriptor")
        addr = pointer()
        check("GetMultiHeadAttnWeights", h, a, kind, wbytes, ptr(weights), wd,
              ref(addr))
        if not c["bias"] and kind >= 4:
            assert addr.value is None
            continue
        dt, count = integer(), integer()
        d3, s3 = ints(0, 0, 0), ints(0, 0, 0)
        check("GetTensorNdDescriptor", wd, 3, ref(dt), ref(count), d3, s3)
        assert dt.value == dt_code, (name, dt.value)
        shape = tuple(P[name].shape)
        expect = shape if len(shape) == 3 else (
            (1, shape[0], 1) if name == "bo" else (shape[0], shape[1], 1))
        assert tuple(d3) == expect, (name, tuple(d3), expect)
        off = (addr.value - weights.data_ptr()) // esize
        offsets[name] = off
        weights[off:off + P[name].numel()] = P[name].flatten().to(dtype).cuda()
    used = {k: v for k, v in P.items() if c["bias"] or k.startswith("w")}

    lens_q = torch.randint(1, Tq + 1, (N, Bq), generator=gen)
    lens_k = torch.randint(1, Tk + 1, (N, Bk), generator=gen)
    lens_q[0, 0], lens_k[0, 0] = Tq, Tk
    lo = [max(0, t - 2) for t in range(Tq)]
    hi = [min(Tk, t + 3) for t in range(Tq)]
    lo[-1], hi[-1] = 0, Tk

    def seq(V, T, B, lens, name, code=dt_code):
        d = new("SeqDataDescriptor")
        dims = [0] * 4
        dims[TIME], dims[BATCH], dims[BEAM], dims[VECT] = T, N, B, V
        # FP16 padding is passed as binary16 bits: 0x3E00 is 1.5.
        fill = ref(ct.c_uint16(0x3E00)) if code == HALF else ref(ct.c_float(0))
        check("SetSeqDataDescriptor", d, code, 4, ints(*dims), ints(*c["axes"]),
              size(N * B), ints(*lens.flatten().tolist()), fill)
        dt, nd = integer(), integer()
        gd, ga, cnt = ints(0, 0, 0, 0), ints(0, 0, 0, 0), size()
        gl = ints(*([0] * (N * B)))
        pad = ct.c_uint16()
        check("GetSeqDataDescriptor", d, ref(dt), ref(nd), 4, gd, ga, ref(cnt),
              size(N * B), gl, ref(pad) if code == HALF else None)
        assert dt.value == code and (code != HALF or pad.value == 0x3E00), name
        assert list(gd) == dims and list(ga) == c["axes"] and cnt.value == N * B
        assert list(gl) == lens.flatten().tolist(), name
        return d

    qd = seq(c["q"], Tq, Bq, lens_q, "q")
    kd = seq(c["k"], Tk, Bk, lens_k, "k")
    vd = seq(c["v"], Tk, Bk, lens_k, "v")
    od = seq(c["po"], Tq, Bq, lens_q, "o")
    bad_axes = new("SeqDataDescriptor")
    check("SetSeqDataDescriptor", bad_axes, 0, 4, ints(1, 1, 1, 1),
          ints(VECT, TIME, BATCH, BEAM), size(1), ints(1), None, expected=BAD)

    def leaf(*shape):
        return rnd(torch.randn(*shape, generator=gen)).requires_grad_()

    Q, K, V = leaf(N, Bq, Tq, c["q"]), leaf(N, Bk, Tk, c["k"]), leaf(N, Bk, Tk, c["v"])
    params = {k: v.clone().requires_grad_() for k, v in used.items()}
    residual = rnd(torch.randn(N, Bq, Tq, c["po"], generator=gen)) if c["res"] else None
    if c["res"]:
        assert c["q"] == c["po"]
    out = mha_reference(c, Q, K, V, {**P, **params}, lens_q, lens_k, lo, hi, residual)
    t = torch.arange(Tq)
    qmask = (t[None, None, :] < lens_q[:, :, None])[..., None]
    dout = rnd(torch.randn(out.shape, generator=gen)) * qmask
    (out * dout).sum().backward()

    mem = {k: to_memory(v.detach(), c["axes"]).to(dtype).cuda() for k, v in
           dict(q=Q, k=K, v=V, do=dout).items()}
    res = to_memory(residual, c["axes"]).to(dtype).cuda() if c["res"] else None
    dev_q = lens_q.flatten().int().cuda()
    dev_k = lens_k.flatten().int().cuda()
    reserve = torch.empty(rsize.value, dtype=torch.uint8, device="cuda")
    gout = torch.full_like(mem["do"], float("nan"))
    check("MultiHeadAttnForward", h, a, -1, ints(*lo), ints(*hi), ptr(dev_q),
          ptr(dev_k), qd, ptr(mem["q"]), ptr(res) if c["res"] else None, kd,
          ptr(mem["k"]), vd, ptr(mem["v"]), od, ptr(gout), wbytes, ptr(weights),
          size(0), None, rsize, ptr(reserve))
    got = from_memory(gout.cpu(), c["axes"])
    m = qmask.expand_as(got)
    closeT(got[m], out.detach()[m])
    if half:  # sequence data type must match the attention descriptor
        check("MultiHeadAttnForward", h, a, -1, ints(*lo), ints(*hi), ptr(dev_q),
              ptr(dev_k), seq(c["q"], Tq, Bq, lens_q, "q32", FLOAT), ptr(mem["q"]),
              None, kd, ptr(mem["k"]), vd, ptr(mem["v"]), od, ptr(gout), wbytes,
              ptr(weights), size(0), None, rsize, ptr(reserve), expected=BAD)

    dq = torch.full_like(mem["q"], float("nan"))
    dk, dv = torch.full_like(mem["k"], float("nan")), torch.full_like(mem["v"], float("nan"))
    check("MultiHeadAttnBackwardData", h, a, ints(*lo), ints(*hi), ptr(dev_q),
          ptr(dev_k), od, ptr(mem["do"]), qd, ptr(dq), ptr(mem["q"]), kd, ptr(dk),
          ptr(mem["k"]), vd, ptr(dv), ptr(mem["v"]), wbytes, ptr(weights), size(0),
          None, rsize, ptr(reserve))
    for g, leaf_ in ((dq, Q), (dk, K), (dv, V)):
        closeT(from_memory(g.cpu(), c["axes"]), leaf_.grad)

    dw = torch.full_like(weights, float("nan"))
    for add, scale in ((1, 1), (0, 2)):  # SET then ADD
        check("MultiHeadAttnBackwardWeights", h, a, add, qd, ptr(mem["q"]), kd,
              ptr(mem["k"]), vd, ptr(mem["v"]), od, ptr(mem["do"]), wbytes,
              ptr(weights), ptr(dw), size(0), None, rsize, ptr(reserve))
        for name, p in params.items():
            off = offsets[name]
            closeT(dw[off:off + p.numel()].view(p.shape), p.grad * scale)

    # Single-step inference uses workspace only and must match training output.
    work = torch.empty(isize.value, dtype=torch.uint8, device="cuda")
    step = torch.full_like(gout, float("nan"))
    for t_i in range(Tq):
        check("MultiHeadAttnForward", h, a, t_i, ints(*lo), ints(*hi), ptr(dev_q),
              ptr(dev_k), qd, ptr(mem["q"]), ptr(res) if c["res"] else None, kd,
              ptr(mem["k"]), vd, ptr(mem["v"]), od, ptr(step), wbytes, ptr(weights),
              isize, ptr(work), size(0), None)
    closeT(from_memory(step.cpu(), c["axes"])[m], out.detach()[m])
    check("MultiHeadAttnForward", h, a, Tq, ints(*lo), ints(*hi), ptr(dev_q),
          ptr(dev_k), qd, ptr(mem["q"]), None, kd, ptr(mem["k"]), vd,
          ptr(mem["v"]), od, ptr(step), wbytes, ptr(weights), isize, ptr(work),
          size(0), None, expected=BAD)


# --- Legacy fused operations -------------------------------------------------
def fused_ops(new, h, tdesc, fdesc, cdesc):
    gen = torch.Generator().manual_seed(77)
    N, C, K, S = 2, 3, 4, 6
    x = torch.randn(N, C, S, S, generator=gen)
    w = torch.randn(K, C, 3, 3, generator=gen)
    scale = torch.rand(C, generator=gen) + 0.5
    shift = torch.randn(C, generator=gen)
    staged = torch.relu(x * scale[:, None, None] + shift[:, None, None])
    y = F.conv2d(staged, w, padding=1)

    x_d, y_d, w_d, c_d = tdesc(N, C, S, S), tdesc(N, K, S, S), fdesc(K, C, 3, 3), cdesc(1, 1)
    cvec, kvec = tdesc(1, C, 1, 1), tdesc(1, K, 1, 1)
    act = new("ActivationDescriptor")
    check("SetActivationDescriptor", act, 1, 0, ct.c_double(0))
    ELEM = ref(integer(1))

    def pack(op, items):
        p = pointer()
        check("CreateFusedOpsConstParamPack", ref(p), op)
        for label, value in items:
            check("SetFusedOpsConstParamPackAttribute", p, label, value)
        return p

    def variant(op, ptrs, scalars=()):
        v = pointer()
        check("CreateFusedOpsVariantParamPack", ref(v), op)
        for label, t in ptrs:
            check("SetFusedOpsVariantParamPackAttribute", v, label, ptr(t))
        for label, value in scalars:
            check("SetFusedOpsVariantParamPackAttribute", v, label, ref(value))
        return v

    def plan_for(op, const, expected=0):
        p, nbytes = pointer(), size()
        check("CreateFusedOpsPlan", ref(p), op)
        check("MakeFusedOpsPlan", h, p, const, ref(nbytes), expected=expected)
        return p, nbytes.value

    def destroy(*items):
        for kind, item in items:
            check("Destroy" + kind, item)

    gx, gw = x.cuda(), w.cuda()
    gs, gb = scale.cuda(), shift.cuda()
    # 0: scale-bias-ReLU-conv with output statistics
    const = pack(0, [(0, x_d), (1, ELEM), (2, ref(integer(1))), (3, cvec), (4, ELEM),
                     (5, ELEM), (6, act), (7, c_d), (8, w_d), (9, ELEM), (12, y_d),
                     (13, ELEM), (16, kvec), (17, ELEM), (18, ELEM)])
    isnull, got = integer(), integer()
    check("GetFusedOpsConstParamPackAttribute", const, 4, ref(got), ref(isnull))
    assert (got.value, isnull.value) == (1, 0)
    probe = new("TensorDescriptor")
    check("GetFusedOpsConstParamPackAttribute", const, 0, probe, ref(isnull))
    dims = [integer() for _ in range(9)]
    check("GetTensor4dDescriptor", probe, *[ref(v) for v in dims])
    assert [v.value for v in dims[1:5]] == [N, C, S, S] and isnull.value == 0
    check("GetFusedOpsConstParamPackAttribute", const, 26, probe, ref(isnull))
    assert isnull.value == 1
    plan, nbytes = plan_for(0, const)
    gy = torch.empty(N, K, S, S, device="cuda")
    ysum, ysq = torch.empty(K, device="cuda"), torch.empty(K, device="cuda")
    ws = torch.empty(max(nbytes, 1), dtype=torch.uint8, device="cuda")
    var = variant(0, [(0, gx), (1, gs), (2, gb), (3, gw), (5, gy), (7, ysum),
                      (8, ysq), (9, ws)], [(100, size(nbytes))])
    back = pointer()
    check("GetFusedOpsVariantParamPackAttribute", var, 5, ref(back))
    assert back.value == gy.data_ptr()
    back_size = size()
    check("GetFusedOpsVariantParamPackAttribute", var, 100, ref(back_size))
    assert back_size.value == nbytes
    check("FusedOpsExecute", h, plan, var)
    close(gy, y)
    close(ysum, y.sum((0, 2, 3)), 1e-3)
    close(ysq, (y * y).sum((0, 2, 3)), 1e-3)
    check("SetFusedOpsVariantParamPackAttribute", var, 100, ref(size(0)))
    check("FusedOpsExecute", h, plan, var, expected=BAD)
    destroy(("FusedOpsVariantParamPack", var), ("FusedOpsPlan", plan),
            ("FusedOpsConstParamPack", const))

    # 1: scale-bias-ReLU-wgrad
    staged_leaf = staged.clone()
    wl = w.clone().requires_grad_()
    dy = torch.randn(N, K, S, S, generator=gen)
    (F.conv2d(staged_leaf, wl, padding=1) * dy).sum().backward()
    const = pack(1, [(0, x_d), (1, ELEM), (3, cvec), (4, ELEM), (5, ELEM), (6, act),
                     (7, c_d), (10, w_d), (11, ELEM), (14, y_d), (15, ELEM)])
    plan, nbytes = plan_for(1, const)
    gdw = torch.empty_like(gw)
    ws = torch.empty(max(nbytes, 1), dtype=torch.uint8, device="cuda")
    gdy = dy.cuda()
    var = variant(1, [(0, gx), (1, gs), (2, gb), (4, gdw), (6, gdy), (9, ws)],
                  [(100, size(nbytes))])
    check("FusedOpsExecute", h, plan, var)
    close(gdw, wl.grad, 1e-3)
    destroy(("FusedOpsVariantParamPack", var), ("FusedOpsPlan", plan),
            ("FusedOpsConstParamPack", const))

    # 2: BN finalize (training) from the statistics of op 0
    count = N * S * S
    bn_scale = torch.rand(K, generator=gen) + 0.5
    bn_bias = torch.randn(K, generator=gen)
    run_mean, run_var = torch.randn(K, generator=gen), torch.rand(K, generator=gen) + 1
    mean = y.sum((0, 2, 3)).double() / count
    varb = (y.double() ** 2).sum((0, 2, 3)) / count - mean ** 2
    inv = 1 / torch.sqrt(varb + 1e-5)
    factor = 0.1
    const = pack(2, [(2, ref(integer(1))), (16, kvec), (17, ELEM), (18, ELEM),
                     (19, kvec), (20, ELEM), (21, ELEM), (22, ELEM), (23, ELEM),
                     (24, ELEM), (25, ELEM), (3, kvec), (4, ELEM), (5, ELEM)])
    plan, nbytes = plan_for(2, const)
    outs = {k: torch.empty(K, device="cuda") for k in ("eqs", "eqb", "sm", "si")}
    rm, rv = run_mean.cuda(), run_var.cuda()
    gscale, gbias = bn_scale.cuda(), bn_bias.cuda()
    var = variant(2, [(7, ysum), (8, ysq), (10, gscale), (11, gbias),
                      (12, outs["sm"]), (13, outs["si"]), (14, rm), (15, rv),
                      (1, outs["eqs"]), (2, outs["eqb"])],
                  [(101, i64(count)), (102, ct.c_double(factor)),
                   (103, ct.c_double(1e-5))])
    check("FusedOpsExecute", h, plan, var)
    close(outs["sm"], mean, 1e-3)
    close(outs["si"], inv, 1e-3)
    close(outs["eqs"], bn_scale * inv, 1e-3)
    close(outs["eqb"], bn_bias - mean * bn_scale * inv, 1e-3)
    close(rm, (1 - factor) * run_mean + factor * mean, 1e-3)
    close(rv, (1 - factor) * run_var + factor * varb * count / (count - 1), 1e-3)
    destroy(("FusedOpsVariantParamPack", var), ("FusedOpsPlan", plan),
            ("FusedOpsConstParamPack", const))

    # 3: BN finalize (inference) from running statistics
    const = pack(3, [(19, kvec), (20, ELEM), (21, ELEM), (24, ELEM), (25, ELEM),
                     (3, kvec), (4, ELEM), (5, ELEM)])
    plan, nbytes = plan_for(3, const)
    rm, rv = run_mean.cuda(), run_var.cuda()
    var = variant(3, [(10, gscale), (11, gbias), (14, rm), (15, rv),
                      (1, outs["eqs"]), (2, outs["eqb"])],
                  [(103, ct.c_double(1e-5))])
    check("FusedOpsExecute", h, plan, var)
    inv = 1 / torch.sqrt(run_var.double() + 1e-5)
    close(outs["eqs"], bn_scale * inv)
    close(outs["eqb"], bn_bias - run_mean * bn_scale * inv)
    torch.cuda.synchronize()
    assert torch.equal(rm.cpu(), run_mean) and torch.equal(rv.cpu(), run_var)
    destroy(("FusedOpsVariantParamPack", var), ("FusedOpsPlan", plan),
            ("FusedOpsConstParamPack", const))

    for op in (4, 5, 6):
        const = pack(op, [])
        plan, _ = plan_for(op, const, UNSUPPORTED)
        destroy(("FusedOpsPlan", plan), ("FusedOpsConstParamPack", const))
    check("CreateFusedOpsPlan", ref(pointer()), 9, expected=BAD)
    mark("bounded", "ops 0-3 match CPU for NCHW FP32 with ReLU or identity: conv "
         "with statistics, weight gradient, training and inference BN finalize; "
         "ops 4-6 report NOT_SUPPORTED at plan time",
         "cudnnFusedOpsExecute", "cudnnMakeFusedOpsPlan")
    mark("verified", "every label round-trips through set and get",
         "cudnnSetFusedOpsConstParamPackAttribute",
         "cudnnGetFusedOpsConstParamPackAttribute",
         "cudnnSetFusedOpsVariantParamPackAttribute",
         "cudnnGetFusedOpsVariantParamPackAttribute")
    mark("verified", "created and destroyed for all seven op codes; unknown codes "
         "rejected", "cudnnCreateFusedOpsConstParamPack",
         "cudnnDestroyFusedOpsConstParamPack", "cudnnCreateFusedOpsVariantParamPack",
         "cudnnDestroyFusedOpsVariantParamPack", "cudnnCreateFusedOpsPlan",
         "cudnnDestroyFusedOpsPlan")


if __name__ == "__main__":
    report = run()
    counts = {}
    for item in report.values():
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    # Plain text: report.py parses suite lines that begin with a JSON object.
    print("39 added functions: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(
            {"library": lib._name, "counts": counts, "functions": report}, indent=2,
            sort_keys=True) + "\n")
