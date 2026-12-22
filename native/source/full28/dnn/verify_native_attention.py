"""Force the registered cuDNN path and compare native training to CPU math."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(1023)
torch.set_num_threads(2)


def test(dtype, m, n, d, causal):
    args = [
        torch.randn(2, length, 3, d).transpose(1, 2).to(dtype) for length in [m, n, n]
    ]
    gpu = [t.cuda().requires_grad_() for t in args]
    cpu = [t.float().requires_grad_() for t in args]
    with sdpa_kernel(SDPBackend.MATH):
        y = F.scaled_dot_product_attention(*cpu, is_causal=causal)
    grad = torch.randn_like(y).to(dtype)
    y.backward(grad.float())
    with (
        sdpa_kernel(SDPBackend.CUDNN_ATTENTION),
        torch.autograd.profiler.profile(use_kineto=False) as prof,
    ):
        actual = F.scaled_dot_product_attention(*gpu, is_causal=causal)
        actual.backward(grad.cuda())
    names = {e.name for e in prof.function_events}
    assert "aten::_scaled_dot_product_cudnn_attention" in names, names
    assert "aten::_scaled_dot_product_cudnn_attention_backward" in names, names
    tol = {torch.float: 3e-5, torch.half: 0.004, torch.bfloat16: 0.03}[dtype]
    for left, right in zip(
        [actual, *[t.grad for t in gpu]], [y, *[t.grad for t in cpu]], strict=True
    ):
        torch.testing.assert_close(left.float().cpu(), right, atol=tol, rtol=tol)


with torch.cuda.stream(torch.cuda.Stream()):
    for dtype in [torch.float, torch.float16, torch.bfloat16]:
        for dims in [(7, 11, 13), (16, 16, 32), (29, 24, 128)]:
            for flag in (False, True):
                test(dtype, *dims, flag)
print("18 native fused attention forward and backward checks passed")


def extended(dtype, mode):
    # An identity value matrix exposes the actual sampled probabilities.
    # Recover the mask and check all three derivatives with CPU autograd.
    dropout = {"drop": 0.35, "full": 1.0}.get(mode, 0.0)
    m, n = 7, 13
    width = n if dropout else 193
    args = [
        torch.randn(2, m, 6, 256).transpose(1, 2),
        torch.randn(2, n, 2, 256).transpose(1, 2),
        torch.eye(n).expand(2, 2, n, n).clone()
        if dropout
        else torch.randn(2, 2, n, width),
    ]
    args = [t.to(dtype) for t in args]
    gpu = [t.cuda().requires_grad_() for t in args]
    q, k, v = [t.float().requires_grad_() for t in args]
    mask = None
    if mode == "boolean":
        mask = torch.rand(m, n) > 0.35
        mask[0] = False
    if mode == "bias":
        mask = torch.randn(6, n, m).transpose(1, 2) * 0.1
    if mode == "drop":
        mask = torch.randn(2, 1, m, n) * 0.1
    causal = mode == "causal"
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):

        def run():
            return F.scaled_dot_product_attention(
                *gpu,
                attn_mask=mask.cuda() if mask is not None else None,
                dropout_p=dropout,
                is_causal=causal,
                enable_gqa=True,
                scale=0.04,
            )

        state = torch.cuda.get_rng_state()
        actual = run()
        if mode == "drop":
            assert not torch.equal(run(), actual)
            torch.cuda.set_rng_state(state)
            torch.testing.assert_close(run(), actual, rtol=0, atol=0)
    logits = q @ k.repeat_interleave(3, dim=1).transpose(-1, -2) * 0.04
    if causal:
        logits = logits.masked_fill(
            ~torch.ones(m, n, dtype=torch.bool).tril(), -torch.inf
        )
    if mask is not None:
        logits = (
            logits.masked_fill(~mask, -torch.inf)
            if mask.dtype == torch.bool
            else logits + mask
        )
    empty = logits.isneginf().all(-1, keepdim=True)
    probs = logits.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    if dropout:
        keep = actual.detach().cpu().ne(0)
        if dropout < 1:
            assert 0.55 < keep.float().mean() < 0.75
            probs = probs * keep / (1 - dropout)
        else:
            probs = probs * 0
    ref = probs @ v.repeat_interleave(3, dim=1)
    grad = torch.randn_like(ref).to(dtype)
    ref.backward(grad.float())
    actual.backward(grad.cuda())
    tol = {torch.float: 5e-5, torch.half: 0.004, torch.bfloat16: 0.035}[dtype]
    for a, b in zip(
        [actual, *[x.grad for x in gpu]], [ref, q.grad, k.grad, v.grad], strict=True
    ):
        torch.testing.assert_close(a.float().cpu(), b, atol=tol, rtol=tol)


with torch.cuda.stream(torch.cuda.Stream()):
    for dtype in [torch.float, torch.half, torch.bfloat16]:
        for mode in ["causal", "boolean", "bias", "drop", "full"]:
            extended(dtype, mode)
print("15 grouped attention, mask, dropout and unequal width checks passed")
