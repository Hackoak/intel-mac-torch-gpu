"""Check ordinary PyTorch modules with and without automatic local routing."""

import copy

import torch
from torch.nn import functional as F


def check(actual, expected, dtype):
    tolerance = {torch.float32: 5e-5, torch.float16: 0.004, torch.bfloat16: 0.035}[
        dtype
    ]
    torch.testing.assert_close(
        actual.detach().float().cpu(),
        expected.detach().float(),
        rtol=tolerance,
        atol=tolerance,
    )


def recurrent(kind, dtype, batch_first, bias, layers, both, enabled=True, hidden=7):
    cls, opts = {
        "relu": (torch.nn.RNN, {"nonlinearity": "relu"}),
        "tanh": (torch.nn.RNN, {}),
        "lstm": (torch.nn.LSTM, {}),
        "gru": (torch.nn.GRU, {}),
    }[kind]
    model = (
        cls(
            5,
            hidden,
            num_layers=layers,
            bias=bias,
            batch_first=batch_first,
            bidirectional=both,
            **opts,
        )
        .to(dtype)
        .float()
    )
    gpu = copy.deepcopy(model).to("cuda", dtype)
    shape = (layers * (2 if both else 1), 3, hidden)

    def leaf(shape):
        return torch.randn(*shape).to(dtype).float().requires_grad_()

    states = [leaf(shape) for _ in range(2 if kind == "lstm" else 1)]
    src = leaf((3, 6, 5) if batch_first else (6, 3, 5))
    gx, *gs = [t.detach().to("cuda", dtype).requires_grad_() for t in (src, *states)]

    def run(m, x, state):
        y, s = m(x, tuple(state) if kind == "lstm" else state[0])
        return [y, *s] if kind == "lstm" else [y, s]

    ref = run(model, src, states)
    grads = [torch.randn_like(r).to(dtype).float() for r in ref]
    torch.autograd.backward(ref, grads)
    with (
        torch.backends.cudnn.flags(enabled=enabled),
        torch.autograd.profiler.profile(use_kineto=False) as prof,
    ):
        out = run(gpu, gx, gs)
        torch.autograd.backward(out, [g.to("cuda", dtype) for g in grads])
        torch.cuda.synchronize()
    n = shape[0] if enabled else 0
    ops = [e.name for e in prof.function_events]
    for op in ("aten::_cudnn_rnn", "aten::_cudnn_rnn_backward"):
        assert ops.count(op) == n, (op, n, ops.count(op))
    for a, e in zip(out, ref, strict=True):
        check(a, e, dtype)
    for a, e in zip(
        [gx, *gs, *gpu.parameters()], [src, *states, *model.parameters()], strict=True
    ):
        check(a.grad, e.grad, dtype)


def spatial():
    for enabled in [False, True]:
        x = torch.randn(2, 3, 6, 7).requires_grad_()
        theta = torch.randn(2, 2, 3).requires_grad_()
        gx = (
            x.detach()
            .cuda()
            .contiguous(memory_format=torch.channels_last)
            .requires_grad_()
        )
        gt = theta.detach().cuda().requires_grad_()

        def run(a, b):
            g = F.affine_grid(b, (2, 3, 4, 8), align_corners=True)
            y = F.grid_sample(a, g, align_corners=True)
            y.sum().backward()
            return y

        ref = run(x, theta)
        with (
            torch.backends.cudnn.flags(enabled=enabled),
            torch.autograd.profiler.profile(use_kineto=False) as prof,
        ):
            y = run(gx, gt)
        ops = {e.name for e in prof.function_events}
        for key in (
            "cudnn_affine_grid_generator",
            "cudnn_grid_sampler",
            "cudnn_grid_sampler_backward",
            "cudnn_affine_grid_generator_backward",
        ):
            assert ("aten::" + key in ops) == enabled, key
        for a, b in [(y, ref), (gx.grad, x.grad), (gt.grad, theta.grad)]:
            check(a, b, torch.float32)


def ctc():
    for device in ("cpu", "cuda"):
        x = torch.randn(9, 2, 5).requires_grad_()
        gx = x.detach().cuda().requires_grad_()
        t = torch.tensor([1, 2, 2, 3], dtype=torch.int32)
        lengths = [[9, 9], [2, 2]]
        ref = F.ctc_loss(x.log_softmax(2), t, *lengths)
        ref.backward()
        if device == "cuda":
            lengths = [
                torch.tensor(length, dtype=torch.int32, device="cuda")
                for length in lengths
            ]
        with torch.autograd.profiler.profile(use_kineto=False) as prof:
            y = F.ctc_loss(gx.log_softmax(2), t.to(device), *lengths)
            y.backward()
        assert any(e.name == "aten::_cudnn_ctc_loss" for e in prof.function_events)
        check(y, ref, torch.float32)
        check(gx.grad, x.grad, torch.float32)


if __name__ == "__main__":
    torch.manual_seed(296)
    torch.set_num_threads(2)
    for kind in ("lstm", "gru", "tanh", "relu"):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for cfg in [(True, True, 2, True), (False, False, 3, False)]:
                print(kind, dtype, cfg, flush=True)
                recurrent(kind, dtype, *cfg)
    recurrent("lstm", torch.float32, False, True, 1, False, False)
    print("Stacked and bidirectional recurrent dispatch passed", flush=True)
    spatial()
    print("Spatial dispatch passed", flush=True)
    ctc()
    print("CTC dispatch passed", flush=True)
