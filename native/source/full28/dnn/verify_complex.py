"""Complex convolution decomposes into real operations in ATen."""

import torch
from torch.nn import functional as F

torch.manual_seed(199)
torch.set_num_threads(2)
with torch.cuda.stream(torch.cuda.Stream()):
    for groups in (1, 2):
        values = [
            torch.randn(shape, dtype=torch.complex64)
            for shape in [(2, 4, 9, 11), (6, 4 // groups, 3, 3)]
        ]
        ref = [t.cdouble().requires_grad_() for t in values]
        gpu = [
            t.cuda().contiguous(memory_format=torch.channels_last).requires_grad_()
            for t in values
        ]
        expected = F.conv2d(*ref, groups=groups)
        dy = torch.randn_like(expected, dtype=torch.complex64)
        expected.backward(dy.cdouble())
        with torch.autograd.profiler.profile(use_kineto=False) as prof:
            out = F.conv2d(*gpu, groups=groups)
            out.backward(dy.cuda())
        assert any(e.name == "aten::cudnn_convolution" for e in prof.function_events)
        for a, b in zip(
            [out, *[t.grad for t in gpu]],
            [expected, *[t.grad for t in ref]],
            strict=True,
        ):
            assert a.is_contiguous(memory_format=torch.channels_last), a.stride()
            torch.testing.assert_close(a.cpu().cdouble(), b, atol=5e-5, rtol=2e-4)
print("Complex64 channels-last real decomposition and gradients passed")
