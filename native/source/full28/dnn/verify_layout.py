"""Check numerical gradients for mixed layouts independently of upstream skips."""

import itertools
import os

import torch
from torch.nn import functional as F

torch.manual_seed(112)
torch.set_num_threads(2)
formats = (torch.contiguous_format, torch.channels_last)
with torch.cuda.stream(torch.cuda.Stream()):
    for dtype, transposed, xfmt, wfmt in itertools.product(
        (torch.float, torch.half, torch.bfloat16), (False, True), formats, formats
    ):
        fn = F.conv_transpose2d if transposed else F.conv2d
        values = [
            torch.randn(16, 8 if transposed else 16, 8, 8),
            torch.randn(8, 4, 3, 3) / 6,
        ]
        cpu = [t.to(dtype).float().requires_grad_() for t in values]
        gpu = [
            t.detach().to("cuda", dtype, memory_format=layout).requires_grad_()
            for t, layout in zip(cpu, [xfmt, wfmt], strict=True)
        ]
        expected = fn(*cpu, padding=1, groups=4)
        grad = torch.randn_like(expected).to(dtype)
        expected.backward(grad.float())
        with torch.autograd.profiler.profile(use_kineto=False) as prof:
            actual = fn(*gpu, padding=1, groups=4)
            actual.backward(grad.cuda())
        assert actual.is_contiguous(memory_format=wfmt), (
            dtype,
            transposed,
            xfmt,
            wfmt,
            actual.stride(),
        )
        assert any("aten::cudnn_convolution" in e.name for e in prof.function_events)
        for a, b in zip(
            [actual, gpu[0].grad, gpu[1].grad],
            [expected, cpu[0].grad, cpu[1].grad],
            strict=True,
        ):
            relative = (a.float().cpu() - b).norm() / b.norm()
            assert (
                relative
                < {torch.float: 1e-4, torch.half: 0.01, torch.bfloat16: 0.05}[dtype]
            ), relative
if os.environ.get("TINYDNN_DIRECT_CONV") == "1":
    print("24 zero-workspace convolution layout and gradient checks passed")
else:
    print("24 grouped convolution mixed layout forward and gradient checks passed")
