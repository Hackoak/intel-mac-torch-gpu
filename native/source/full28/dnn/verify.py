"""Exercise the isolated compatibility build, without patching dispatch at runtime."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.backends import cudnn


def compare(actual, expected, dtype):
    error = []
    for a, e in zip(actual, expected, strict=True):
        assert a.is_cuda and a.shape == e.shape
        err = (
            (a.detach().float().cpu() - e.detach()).norm()
            / e.detach().norm().clamp_min(0.001)
        ).item()
        assert (
            err
            < {torch.float32: 1e-4, torch.float16: 0.01, torch.bfloat16: 0.05}[dtype]
        ), err
        error.append(err)
    return max(error)


def conv(shape, dtype, enabled):
    ci, co, n, k, s, g = shape
    p = int(k == 3)
    cpu = [
        t.to(dtype).float().requires_grad_()
        for t in (
            torch.randn(2, ci, n, n),
            torch.randn(co, ci // g, k, k) / (ci * k * k / g) ** 0.5,
            torch.randn(co) * 0.1,
        )
    ]
    expected = F.conv2d(*cpu, stride=s, padding=p, groups=g)
    dy = torch.randn_like(expected).to(dtype).float()
    refs = [expected, *torch.autograd.grad(expected, cpu, dy)]
    tensors = [v.detach().to("cuda", dtype).requires_grad_() for v in cpu]
    with cudnn.flags(enabled=enabled, allow_tf32=False):
        with torch.autograd.profiler.profile(use_kineto=False) as prof:
            result = F.conv2d(*tensors, stride=s, padding=p, groups=g)
            actual = [
                result,
                *torch.autograd.grad(result, tensors, dy.to("cuda", dtype)),
            ]
            torch.cuda.synchronize()
    ops = {event.name for event in prof.function_events}
    selected = "aten::cudnn_convolution" in ops
    assert selected == (enabled and g != ci), ops
    err = compare(actual, refs, dtype)
    direct = None
    if enabled:
        out = torch.ops.aten.cudnn_convolution.default(
            tensors[0].detach(),
            tensors[1].detach(),
            [p, p],
            [s, s],
            [1, 1],
            g,
            False,
            False,
            False,
        )
        direct = compare([out], [expected - cpu[2][None, :, None, None]], dtype)
    return {
        "shape": shape,
        "dtype": str(dtype),
        "enabled": enabled,
        "selected": selected,
        "max_relative_l2": err,
        "direct": direct,
    }


def norm(dtype, training):
    cpu = torch.nn.BatchNorm2d(12)
    cpu.weight.data.normal_()
    cpu.bias.data.normal_()
    gpu = torch.nn.BatchNorm2d(12).cuda()
    gpu.load_state_dict(cpu.state_dict())
    x = torch.randn(4, 12, 9, 11).to(dtype).float().requires_grad_()
    dy = torch.randn_like(x).to(dtype).float()
    gx = x.detach().cuda().to(dtype).requires_grad_()
    ref = cpu.train(training)(x)
    ref.backward(dy)
    with torch.autograd.profiler.profile(use_kineto=False) as prof:
        out = gpu.train(training)(gx)
        out.backward(dy.cuda().to(dtype))
        torch.cuda.synchronize()
    ops = {evt.name for evt in prof.function_events}
    assert "aten::cudnn_batch_norm" in ops, ops
    if training:
        assert "aten::cudnn_batch_norm_backward" in ops, ops

    def values(m, x, y):
        return [y, x.grad, m.weight.grad, m.bias.grad, m.running_mean, m.running_var]

    return compare(values(gpu, gx, out), values(cpu, x, ref), dtype)


if __name__ == "__main__":
    assert (Path(torch.__file__).parent / "lib/libtinycudnn.dylib").is_file()
    assert (
        torch.cuda.is_available()
        and cudnn.is_available()
        and torch._C._cudnn.implementation == "TinyDNN"
    )
    torch.set_num_threads(2)
    torch.manual_seed(286)
    torch.backends.cuda.matmul.allow_tf32 = False
    checks = []
    for shape in [
        (3, 24, 33, 2, 1, 1),
        (24, 64, 32, 3, 1, 1),
        (64, 192, 16, 3, 1, 1),
        (192, 256, 8, 3, 1, 1),
        (16, 32, 32, 3, 2, 1),
        (16, 16, 32, 3, 1, 16),
        (16, 24, 13, 3, 1, 4),
        (3, 7, 9, 1, 1, 1),
    ]:
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            for enabled in (False, True):
                print(shape, dtype, enabled, flush=True)
                checks.append(conv(shape, dtype, enabled))
    norms = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for training in (True, False):
            print("BN", dtype, training, flush=True)
            norms[str(dtype) + str(training)] = norm(dtype, training)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        extra = conv((8, 12, 11, 3, 1, 1), torch.float32, True)
        norm(torch.float32, True)
    stream.synchronize()
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "conv": checks,
                "norm": norms,
                "stream": extra,
            },
            allow_nan=False,
        )
    )
