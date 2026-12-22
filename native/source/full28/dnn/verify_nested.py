"""Nested public SDPA should use one dense CUDA call per variable-length example."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(263)
torch.set_num_threads(2)


def check(dtype, causal):
    cpu = [
        [torch.randn(3, m, 32).to(dtype).float().requires_grad_() for m in lengths]
        for lengths in [(3, 5, 17), (7, 4, 13), (7, 4, 13)]
    ]
    gpu = [
        torch.nested.nested_tensor(row, device="cuda", dtype=dtype, requires_grad=True)
        for row in cpu
    ]
    with sdpa_kernel(SDPBackend.MATH):
        refs = [
            F.scaled_dot_product_attention(*args, is_causal=causal)
            for args in zip(*cpu, strict=True)
        ]
    gradients = [torch.randn_like(ref).to(dtype) for ref in refs]
    torch.autograd.backward(refs, [grad.float() for grad in gradients])
    with (
        sdpa_kernel(SDPBackend.CUDNN_ATTENTION),
        torch.autograd.profiler.profile(use_kineto=False) as prof,
    ):
        out = F.scaled_dot_product_attention(*gpu, is_causal=causal)
        out.values().backward(torch.cat([g.flatten() for g in gradients]).cuda())
    names = [event.name for event in prof.function_events]
    for suffix in ("", "_backward"):
        assert names.count("aten::_scaled_dot_product_cudnn_attention" + suffix) == len(
            refs
        )
    tol = {torch.float: 5e-5, torch.half: 0.005, torch.bfloat16: 0.035}[dtype]
    for actual, expected in zip(
        [out, *[t.grad for t in gpu]],
        [refs, *[[t.grad for t in row] for row in cpu]],
        strict=True,
    ):
        for left, right in zip(actual.unbind(), expected, strict=True):
            torch.testing.assert_close(left.float().cpu(), right, rtol=tol, atol=tol)


with torch.cuda.stream(torch.cuda.Stream()):
    for precision in [torch.float, torch.half, torch.bfloat16]:
        for flag in [False, True]:
            check(precision, flag)
    packed = torch.nested.nested_tensor(
        [torch.randn(m, 3 * 16 * 64) for m in (64, 53, 11, 37, 61, 24, 49, 57)],
        device="cuda",
        dtype=torch.half,
    )
    qkv = [
        t.view(8, -1, 16, 64).transpose(1, 2).contiguous()
        for t in packed.chunk(3, dim=-1)
    ]
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        actual = F.scaled_dot_product_attention(*qkv)
    for result, args in zip(
        actual.unbind(), zip(*(t.unbind() for t in qkv), strict=True), strict=True
    ):
        ref = F.scaled_dot_product_attention(*(t.float().cpu() for t in args))
        torch.testing.assert_close(result.float().cpu(), ref, rtol=0.01, atol=0.002)
print("Six nested attention gradient checks and packed QKV inference passed")
