"""P2.7 27-H (torch.cuda.jiterator) and 27-J (flash attention) in the wheel.

Jiterator: elementwise kernels written as C++ strings, compiled at run time through NVRTC (nvrtc.c) and launched by
PyTorch: a binary op with a scalar argument, broadcasting, type promotion, complex and half inputs, and a
multi-output kernel. Flash attention: torch.backends.cuda reports it, and scaled_dot_product_attention restricted to
the flash backend matches the math backend in float16 and bfloat16, with and without causal masking, forward and
backward, at several head dimensions and an odd sequence length.
"""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

checks = 0
# Compiled kernels contract a*x+y into one fused multiply-add, so float results differ from eager in the last
# bits; atol 1e-5 accepts that, as for TorchScript fusion (verify_nvrtc.py).


def check(cond, what):
    global checks
    checks += 1
    assert cond, what


torch.manual_seed(0)
dev = "cuda"

# ---- jiterator ---------------------------------------------------------------------------------------------------
code = "template <typename T> T my_axpy(T x, T y, T alpha) { return alpha * x + y; }"
axpy = torch.cuda.jiterator._create_jit_fn(code, alpha=1.0)
x = torch.randn(1000, 33, device=dev)
y = torch.randn(1000, 33, device=dev)
check(torch.allclose(axpy(x, y), x + y, atol=1e-5), "jiterator: default scalar argument")
check(torch.allclose(axpy(x, y, alpha=2.5), 2.5 * x + y, atol=1e-5), "jiterator: scalar argument given")
check(torch.allclose(axpy(x, y[0]), x + y[0], atol=1e-5), "jiterator: broadcasting")
xh, yh = x.half(), y.half()
check(torch.allclose(axpy(xh, yh).float(), (xh.float() + yh.float()), atol=2e-3), "jiterator: half")
xi = torch.randint(-5, 5, (64,), device=dev)
check(torch.equal(axpy(xi, xi, alpha=3), 3 * xi + xi), "jiterator: integers")
zc = torch.randn(256, device=dev, dtype=torch.complex64)
check(torch.allclose(axpy(zc, zc), 2 * zc, atol=1e-5), "jiterator: complex")
mcode = "template <typename T> void sum_and_diff(T a, T b, T& s, T& d) { s = a + b; d = a - b; }"
both = torch.cuda.jiterator._create_multi_output_jit_fn(mcode, num_outputs=2)
s_, d_ = both(x, y)
check(torch.allclose(s_, x + y, atol=1e-5) and torch.allclose(d_, x - y, atol=1e-5), "jiterator: two outputs")

# ---- flash attention -----------------------------------------------------------------------------------------------
check(torch.backends.cuda.is_flash_attention_available(), "flash attention is available")
for dtype in (torch.float16, torch.bfloat16):
    for head in (64, 128):
        for causal in (False, True):
            q, k, v = (torch.randn(2, 4, 77, head, device=dev, dtype=dtype, requires_grad=True) for _ in range(3))
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            g = torch.randn_like(out)
            out.backward(g)
            grads = [t.grad.clone() for t in (q, k, v)]
            for t in (q, k, v):
                t.grad = None
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
            ref.backward(g.float())
            tol = 2e-2 if dtype == torch.float16 else 6e-2
            label = f"{dtype} head {head} causal {causal}"
            check((out.float() - ref).abs().max().item() < tol, f"flash forward {label}")
            for a, t in zip(grads, (q, k, v)):
                check((a.float() - t.grad.float()).abs().max().item() < 4 * tol, f"flash backward {label}")
# The flash backend is the one chosen by default for this shape on sm_86.
q = torch.randn(1, 8, 256, 64, device=dev, dtype=torch.float16)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
    F.scaled_dot_product_attention(q, q, q)
check(any("flash" in e.name for e in prof.events()), "the default dispatch picks flash attention")

print(f"Jiterator and flash attention: {checks} checks passed")
