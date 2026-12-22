"""The key and value head counts may independently divide the query count."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(879)
torch.set_num_threads(2)


def check(heads, kheads, vheads, dtype, causal):
    ref = [
        torch.randn(2, h, m, w).to(dtype).float().requires_grad_()
        for h, m, w in [(heads, 23, 64), (kheads, 37, 64), (vheads, 37, 41)]
    ]
    gpu = [t.detach().to("cuda", dtype).requires_grad_() for t in ref]
    q, k, v = ref
    with sdpa_kernel(SDPBackend.MATH):
        y = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(heads // kheads, 1),
            v.repeat_interleave(heads // vheads, 1),
            is_causal=causal,
        )
    dy = torch.randn_like(y).to(dtype)
    y.backward(dy.float())
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out = F.scaled_dot_product_attention(*gpu, enable_gqa=True, is_causal=causal)
        out.backward(dy.cuda())
    tol = {torch.float: 7e-5, torch.half: 0.006, torch.bfloat16: 0.04}[dtype]
    for left, right in zip(
        [out, *[t.grad for t in gpu]], [y, *[t.grad for t in ref]], strict=True
    ):
        torch.testing.assert_close(left.float().cpu(), right, atol=tol, rtol=tol)


with torch.cuda.stream(torch.cuda.Stream()):
    for dtype in [torch.float, torch.half, torch.bfloat16]:
        check(32, 8, 4, dtype, True)
        check(12, 3, 4, dtype, False)
    x = torch.randn(2, 4, 1, 64, device="cuda", dtype=torch.half, requires_grad=True)
    ref = x.detach().float().cpu().requires_grad_()
    for t, backend in [(x, SDPBackend.CUDNN_ATTENTION), (ref, SDPBackend.MATH)]:
        q = t.transpose(1, 2)
        with sdpa_kernel(backend):
            y = (
                F.scaled_dot_product_attention(q, q, q)
                .transpose(1, 2)
                .reshape(2, 64, 4)
            )
        y.backward(y.detach())
    torch.testing.assert_close(x.grad.float().cpu(), ref.grad, atol=0.007, rtol=0.007)
print("Independent key and value head groups and singleton transpose gradients passed")

# Keep the sequence lengths and widths from the upstream cases. Reduce batch
# and head count for a bounded CPU reference on this machine.
with torch.cuda.stream(torch.cuda.Stream()):
    for m, n, width, dv, dtype in [
        (157, 6404, 128, 128, torch.half),
        (640, 640, 256, 64, torch.bfloat16),
    ]:
        cpu = [
            torch.randn(1, 2, length, dim).to(dtype).float().requires_grad_()
            for length, dim in ((m, width), (n, width), (n, dv))
        ]
        gpu = [v.detach().to("cuda", dtype).requires_grad_() for v in cpu]
        mask = torch.rand(1, 1, m, n) > 0.5
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(*cpu, attn_mask=mask)
        dy = torch.randn_like(expected).to(dtype)
        expected.backward(dy.float())
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            value = F.scaled_dot_product_attention(*gpu, attn_mask=mask.cuda())
            value.backward(dy.cuda())
        tol = 0.003 if dtype == torch.half else 0.02
        for left, right in zip(
            [value, *[t.grad for t in gpu]],
            [expected, *[t.grad for t in cpu]],
            strict=True,
        ):
            torch.testing.assert_close(left.float().cpu(), right, atol=tol, rtol=tol)
print("Masked 157 by 6404 and width 256 long attention gradients passed")
