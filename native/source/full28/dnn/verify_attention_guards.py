"""Ensure a trainable mask, deterministic mode and wide heads retain safe paths."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(874)
torch.set_num_threads(2)
for case in ("bias", "deterministic", "wide"):
    width = 257 if case == "wide" else 32
    cpu = [torch.randn(1, 2, 7, width, requires_grad=True) for _ in range(3)]
    if case == "bias":
        cpu.append(torch.randn(7, 7, requires_grad=True))
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(*cpu)
    dy = torch.randn_like(ref)
    ref.backward(dy)
    try:
        torch.use_deterministic_algorithms(case == "deterministic")
        with (
            sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]),
            torch.autograd.profiler.profile(use_kineto=False) as prof,
        ):
            out = F.scaled_dot_product_attention(*gpu)
            out.backward(dy.cuda())
        names = {e.name for e in prof.function_events}
        assert "aten::_scaled_dot_product_cudnn_attention" not in names, case
        assert "aten::_scaled_dot_product_attention_math" in names, case
    finally:
        torch.use_deterministic_algorithms(False)
    for left, right in zip(
        [out, *[x.grad for x in gpu]], [ref, *[x.grad for x in cpu]], strict=True
    ):
        torch.testing.assert_close(left.cpu(), right, atol=4e-5, rtol=4e-5)
print("Trainable bias, deterministic backward and wide attention fallback passed")
