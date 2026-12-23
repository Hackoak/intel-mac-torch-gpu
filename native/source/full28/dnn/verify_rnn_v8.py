"""Verify the cudnnRNN v8 API against CPU PyTorch (26-H).

Covers stacked layers, both directions, LSTM projection, per-sequence lengths
and the three RNN data layouts. Each case checks training and inference
outputs, final states, padding fill, data gradients and SET/ADD weight
gradients against nn.RNN/LSTM/GRU over packed sequences.
Usage: TINYDNN_LIB=<dylib> python -I verify_rnn_v8.py
"""

import ctypes as ct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_api import UNSUPPORTED, check, ptr  # noqa: E402

SEQ, PACKED, BATCH = 0, 1, 2  # cudnnRNNDataLayout_t
ref = ct.byref


def ints(*values):
    return (ct.c_int * len(values))(*values)


def close(actual, expected, tol=5e-4):
    torch.testing.assert_close(
        actual.detach().cpu().double(), expected.detach().double(), rtol=tol, atol=tol
    )


def to_user(seq, lengths, layout):
    """[T, B, V] sequence-major tensor -> the user layout (padding left as is)."""
    if layout == SEQ:
        return seq.clone()
    if layout == BATCH:
        return seq.transpose(0, 1).contiguous()
    T = seq.shape[0]
    return torch.cat([seq[t, : int((lengths > t).sum())] for t in range(T)])


def from_user(buf, lengths, layout, T, B):
    if layout == SEQ:
        return buf.clone()
    if layout == BATCH:
        return buf.transpose(0, 1).contiguous()
    out = torch.zeros(T, B, buf.shape[-1], dtype=buf.dtype, device=buf.device)
    row = 0
    for t in range(T):
        n = int((lengths > t).sum())
        out[t, :n] = buf[row : row + n]
        row += n
    return out


def run(case, gen):
    mode, layers, bidir, proj, layout = (
        case["mode"], case["layers"], case["bidir"], case["proj"], case["layout"])
    T, B, In, H = 6, 4, 5, 7
    P = proj or H
    dirs = 2 if bidir else 1
    kind = {0: "RNN_RELU", 1: "RNN_TANH", 2: "LSTM", 3: "GRU"}[mode]
    if mode == 2:
        net = torch.nn.LSTM(In, H, layers, bidirectional=bidir, proj_size=proj or 0)
    elif mode == 3:
        net = torch.nn.GRU(In, H, layers, bidirectional=bidir)
    else:
        net = torch.nn.RNN(In, H, layers, nonlinearity="relu" if mode == 0 else "tanh",
                           bidirectional=bidir)
    lengths = torch.randint(1, T + 1, (B,), generator=gen)
    lengths[0] = T
    if layout == PACKED:
        lengths = lengths.sort(descending=True).values
    valid = (torch.arange(T)[:, None] < lengths[None, :])  # [T, B]

    with torch.cuda.stream(torch.cuda.Stream()), ExitStack() as stack:
        keep = []

        def new(kind_=""):
            p = ct.c_void_p()
            check("Create" + kind_, ref(p))
            stack.callback(check, "Destroy" + kind_, p)
            return p

        def dev(t):
            g = t.detach().contiguous().cuda()
            keep.append(g)
            return g

        h = new()
        check("SetStream", h, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
        r = new("RNNDescriptor")
        check("SetRNNDescriptor_v8", r, 0, mode, 2, int(bidir), 0, 0, 0, 0, In, H, P,
              layers, None, 1)
        got = [ct.c_int() for _ in range(12)]  # algo .. layers
        drop = ct.c_void_p()
        check("GetRNNDescriptor_v8", r, *[ref(v) for v in got], ref(drop),
              ref(ct.c_uint32()))
        assert [v.value for v in got[3:4] + got[8:12]] == [int(bidir), In, H, P, layers]

        fill = -7.0
        x_d, y_d = new("RNNDataDescriptor"), new("RNNDataDescriptor")
        lens = ints(*lengths.tolist())
        check("SetRNNDataDescriptor", x_d, 0, layout, T, B, In, lens, None)
        check("SetRNNDataDescriptor", y_d, 0, layout, T, B, dirs * P, lens,
              ref(ct.c_float(fill)))
        dt, lay, st, bt, wd = [ct.c_int() for _ in range(5)]
        back, pad = ints(*([0] * B)), ct.c_float()
        check("GetRNNDataDescriptor", y_d, ref(dt), ref(lay), ref(st), ref(bt), ref(wd),
              B, back, ref(pad))
        assert (lay.value, st.value, bt.value, wd.value, pad.value) == \
            (layout, T, B, dirs * P, fill) and list(back) == lengths.tolist()

        h_d, c_d = new("TensorDescriptor"), new("TensorDescriptor")
        check("SetTensorNdDescriptor", h_d, 0, 3, ints(layers * dirs, B, P),
              ints(B * P, P, 1))
        check("SetTensorNdDescriptor", c_d, 0, 3, ints(layers * dirs, B, H),
              ints(B * H, H, 1))
        cell = c_d if mode == 2 else None

        wsize, work_b, res_b = ct.c_size_t(), ct.c_size_t(), ct.c_size_t()
        check("GetRNNWeightSpaceSize", h, r, ref(wsize))
        check("GetRNNTempSpaceSizes", h, r, 1, x_d, ref(work_b), ref(res_b))
        params = list(net.parameters())
        flat = torch.cat([p.detach().flatten() for p in params])
        assert flat.numel() * 4 == wsize.value, (kind, flat.numel() * 4, wsize.value)
        w = dev(flat)
        # Every pseudo-layer and matrix id points where PyTorch keeps it.
        named = dict(net.named_parameters())
        starts, at = {}, 0
        for name, p_ in named.items():
            starts[name] = at
            at += p_.numel()
        G = {0: 1, 1: 1, 2: 4, 3: 3}[mode]
        md, bd = new("TensorDescriptor"), new("TensorDescriptor")
        for layer in range(layers):
            for d in range(dirs):
                sfx = f"_l{layer}" + ("_reverse" if d else "")
                ids = list(range(2 * G)) + ([8] if proj else [])
                for lid in ids:
                    mat, bias = ct.c_void_p(), ct.c_void_p()
                    check("GetRNNWeightParams", h, r, layer * dirs + d, wsize, ptr(w),
                          lid, md, ref(mat), bd, ref(bias))
                    if lid == 8:
                        want = starts["weight_hr" + sfx]
                        assert bias.value is None
                    else:
                        part = "ih" if lid < G else "hh"
                        g = lid % G
                        rows = H
                        cols = named[f"weight_{part}{sfx}"].shape[1]
                        want = starts[f"weight_{part}{sfx}"] + g * rows * cols
                        assert bias.value == w.data_ptr() + 4 * (
                            starts[f"bias_{part}{sfx}"] + g * H)
                    assert mat.value == w.data_ptr() + 4 * want, (kind, layer, d, lid)

        work = torch.empty(work_b.value, dtype=torch.uint8, device="cuda")
        res = torch.empty(res_b.value, dtype=torch.uint8, device="cuda")
        scratch = (work_b, ptr(work), res_b, ptr(res))

        x = torch.randn(T, B, In, generator=gen)
        x_pad = x.clone()
        x_pad[~valid] = float("nan")  # padding must be ignored
        hx = torch.randn(layers * dirs, B, P, generator=gen)
        cx = torch.randn(layers * dirs, B, H, generator=gen)
        xr = x.clone().requires_grad_()
        hxr, cxr = hx.clone().requires_grad_(), cx.clone().requires_grad_()
        packed = pack_padded_sequence(xr, lengths, enforce_sorted=False)
        out_p, state = net(packed, (hxr, cxr) if mode == 2 else hxr)
        out, _ = pad_packed_sequence(out_p, total_length=T)
        hn, cn = state if mode == 2 else (state, None)

        ux = dev(to_user(x_pad, lengths, layout))
        uy_shape = to_user(torch.zeros(T, B, dirs * P), lengths, layout).shape
        ghx, gcx = dev(hx), dev(cx)
        for train in (0, 1):
            uy = torch.full(uy_shape, 123.0, device="cuda")
            ghy = torch.full((layers * dirs, B, P), 123.0, device="cuda")
            gcy = torch.full((layers * dirs, B, H), 123.0, device="cuda")
            check("RNNForward", h, r, train, None, x_d, ptr(ux), y_d, ptr(uy), h_d,
                  ptr(ghx), ptr(ghy), cell, ptr(gcx) if cell else None,
                  ptr(gcy) if cell else None, wsize, ptr(w), work_b, ptr(work),
                  res_b if train else ct.c_size_t(0), ptr(res) if train else None)
            y_seq = from_user(uy.cpu(), lengths, layout, T, B)
            close(y_seq[valid], out.detach()[valid])
            if layout != PACKED:
                assert (y_seq[~valid] == fill).all(), "padding fill"
            close(ghy, hn)
            if mode == 2:
                close(gcy, cn)

        dy = torch.randn(T, B, dirs * P, generator=gen) * valid[..., None]
        dhy = torch.randn(layers * dirs, B, P, generator=gen)
        dcy = torch.randn(layers * dirs, B, H, generator=gen)
        loss = (out * dy).sum() + (hn * dhy).sum() + ((cn * dcy).sum() if mode == 2 else 0)
        loss.backward()
        dy_pad = dy.clone()
        dy_pad[~valid] = float("nan")
        udy = dev(to_user(dy_pad, lengths, layout))
        udx = torch.zeros_like(ux)
        gdhx = torch.zeros(layers * dirs, B, P, device="cuda")
        gdcx = torch.zeros(layers * dirs, B, H, device="cuda")
        check("RNNBackwardData_v8", h, r, None, y_d, ptr(uy), ptr(udy), x_d, ptr(udx),
              h_d, ptr(ghx), ptr(dev(dhy)), ptr(gdhx), cell, ptr(gcx) if cell else None,
              ptr(dev(dcy)) if cell else None, ptr(gdcx) if cell else None, wsize,
              ptr(w), *scratch)
        dx_seq = from_user(udx.cpu(), lengths, layout, T, B)
        close(dx_seq[valid], xr.grad[valid])
        close(gdhx, hxr.grad)
        if mode == 2:
            close(gdcx, cxr.grad)
        grads = torch.cat([p.grad.flatten() for p in params])
        dw = torch.full_like(w, float("nan"))
        for wmode, scale in ((1, 1), (0, 2)):  # CUDNN_WGRAD_MODE_SET, then ADD
            check("RNNBackwardWeights_v8", h, r, wmode, None, x_d, ptr(ux), h_d,
                  ptr(ghx), y_d, ptr(uy), wsize, ptr(dw), *scratch)
            close(dw, grads * scale, 1e-3)
        torch.cuda.synchronize()
    print(f"RNN v8 {kind} layers={layers} dirs={dirs} proj={proj or 0} "
          f"layout={['seq', 'packed', 'batch'][layout]} passed")


def limits():
    with ExitStack() as stack:
        r = ct.c_void_p()
        check("CreateRNNDescriptor", ref(r))
        stack.callback(check, "DestroyRNNDescriptor", r)
        # Accepted limits: bias modes other than double, skip input, FP16 data.
        for bias, inp, dtype in ((1, 0, 0), (0, 0, 0), (2, 1, 0), (2, 0, 2)):
            check("SetRNNDescriptor_v8", r, 0, 2, bias, 0, inp, dtype, dtype, 0, 5, 7,
                  7, 2, None, 0, expected=UNSUPPORTED)


if __name__ == "__main__":
    torch.manual_seed(26)
    torch.set_num_threads(2)
    gen = torch.Generator().manual_seed(268)
    limits()
    for case in [
        dict(mode=2, layers=2, bidir=True, proj=4, layout=SEQ),
        dict(mode=2, layers=2, bidir=False, proj=3, layout=PACKED),
        dict(mode=2, layers=1, bidir=True, proj=0, layout=BATCH),
        dict(mode=3, layers=2, bidir=True, proj=0, layout=BATCH),
        dict(mode=3, layers=1, bidir=False, proj=0, layout=PACKED),
        dict(mode=1, layers=3, bidir=False, proj=0, layout=PACKED),
        dict(mode=0, layers=2, bidir=True, proj=0, layout=SEQ),
    ]:
        run(case, gen)
    print("RNN v8 layers, directions, projection, lengths and layouts passed")
