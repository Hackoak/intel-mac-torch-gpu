"""Compare dense fused attention with CPU autograd over changing shapes."""

import ctypes as ct
import sys

import torch

run = ct.CDLL(sys.argv[1]).tinyAttention
run.argtypes = [
    ct.c_void_p,
    *([ct.c_int] * 4),
    ct.c_float,
    ct.c_int,
    *([ct.c_void_p] * 9),
]
torch.manual_seed(8192)
torch.set_num_threads(2)


def verify(m, n, d, causal):
    q, k, v = [torch.randn(2, 3, steps, d, requires_grad=True) for steps in [m, n, n]]
    scale = 0.85 / d**0.5
    logits = (q @ k.transpose(-1, -2)) * scale
    if causal:
        logits = logits.masked_fill(
            torch.ones(m, n, dtype=torch.bool).triu(1), -torch.inf
        )
    expected = logits.softmax(-1) @ v
    grad = torch.randn_like(expected)
    expected.backward(grad)
    inputs = [t.detach().cuda() for t in (q, k, v)]
    out = torch.empty_like(inputs[0])
    stats = torch.empty(2, 3, m, device="cuda")
    derivatives = [grad.cuda()] + [torch.empty_like(t) for t in inputs]
    for backward in [False, True]:
        tensors = inputs + [out, stats] + (derivatives if backward else [None] * 4)
        status = run(
            torch.cuda.current_stream().cuda_stream,
            6,
            m,
            n,
            d,
            scale,
            causal,
            *(t.data_ptr() if t is not None else None for t in tensors),
        )
        assert status == 0, status
    for a, b in zip(
        [out, stats, *derivatives[1:]],
        [expected, logits.logsumexp(-1), q.grad, k.grad, v.grad],
        strict=True,
    ):
        torch.testing.assert_close(a.cpu(), b, rtol=5e-5, atol=2e-5)


with torch.cuda.stream(torch.cuda.Stream()):
    for m, n, d in [
        (1, 1, 1),
        (7, 11, 13),
        (17, 9, 32),
        (33, 33, 64),
        (32, 40, 128),
        (7, 11, 13),
    ]:
        for causal in [False, True]:
            verify(m, n, d, causal)
print("12 fused attention forward, logsumexp and backward comparisons passed")
