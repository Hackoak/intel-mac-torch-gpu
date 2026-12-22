"""Check that unsupported inputs bypass the local CUDA implementation."""

import torch
from torch.nn import functional as F

x = torch.randn(2, 4, 8, 8, device="cuda")
w = torch.randn(4, 4, 3, 3, device="cuda")


def selected(weight, dilation=1, transposed=False):
    return torch._C._select_conv_backend(
        x, weight, None, [1, 1], [0, 0], [dilation] * 2, transposed, [0, 0], 1
    ) == (
        torch._C._ConvBackend.CudnnTranspose
        if transposed
        else torch._C._ConvBackend.Cudnn
    )


with torch.backends.cudnn.flags(enabled=True):
    assert selected(w)
    assert not selected(w, dilation=2)
    assert selected(w, transposed=True)
    try:
        assert not selected(w[:, :, :0])
    except RuntimeError as error:
        assert "kernel" in str(error).lower(), error
    bias = torch.randn(8, device="cuda")[::2]
    assert not bias.is_contiguous()
    args = [torch.zeros_like(bias), torch.ones_like(bias), torch.ones_like(bias), bias]
    with torch.autograd.profiler.profile(use_kineto=False) as trace:
        y = F.batch_norm(x, *args)
    assert "aten::cudnn_batch_norm" not in {e.name for e in trace.function_events}
    torch.testing.assert_close(y.cpu(), F.batch_norm(x.cpu(), *(a.cpu() for a in args)))

with torch.backends.cudnn.flags(enabled=True, deterministic=True):
    assert not selected(w)
print("Fallback checks passed")


def recurrent_fallback(packed):
    from copy import deepcopy

    from torch.nn.utils.rnn import pack_padded_sequence

    model = torch.nn.LSTM(4, 6, proj_size=0 if packed else 3)
    device_model = deepcopy(model).cuda()
    x = torch.randn(5, 2, 4, requires_grad=True)
    gpu = x.detach().cuda().requires_grad_()

    def run(net, value):
        seq = pack_padded_sequence(value, [5, 2]) if packed else value
        y, (h, c) = net(seq)
        out = y.data if packed else y
        (out.sum() + h.sum() + c.sum()).backward()
        return out, h, c, value.grad, *(v.grad for v in net.parameters())

    reference = run(model, x)
    with torch.autograd.profiler.profile(use_kineto=False) as trace:
        actual = run(device_model, gpu)
    assert "aten::_cudnn_rnn" not in {e.name for e in trace.function_events}
    for result, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(result.cpu(), expected, atol=1e-5, rtol=1e-4)


torch.manual_seed(961)
with torch.backends.cudnn.flags(enabled=False):
    recurrent_fallback(True)
    recurrent_fallback(False)
print("Packed and projected LSTM fallback passed")
