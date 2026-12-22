"""Reference checks for convolution layout, transpose and native dropout dispatch."""

import torch
from torch.nn import functional as F


def convolution(dtype, volume):
    shape = (2, 4, 5, 7, 8) if volume else (2, 4, 6, 7)
    filt = (6, 2, 3, 3, 3) if volume else (4, 3, 3, 3)
    fmt = torch.channels_last_3d if volume else torch.channels_last

    def leaf(s):
        return (torch.randn(s) * 0.25).to(dtype).float().requires_grad_()

    cpu = [leaf(shape), leaf(filt), leaf((6,))]
    gpu = [
        t.detach()
        .to("cuda", dtype)
        .contiguous(memory_format=fmt if t.dim() > 1 else torch.contiguous_format)
        .requires_grad_()
        for t in cpu
    ]

    def op(args):
        if volume:
            return F.conv3d(*args, padding=1, stride=(2, 1, 2), groups=2)
        return F.conv_transpose2d(
            *args, padding=1, stride=2, output_padding=1, groups=2
        )

    ref = op(cpu)
    g = leaf(ref.shape).detach()
    ref.backward(g)
    with torch.autograd.profiler.profile(use_kineto=False) as trace:
        out = op(gpu)
        out.backward(g.to("cuda", dtype))
    key = "aten::cudnn_convolution" + ("" if volume else "_transpose")
    assert key in {e.name for e in trace.function_events}, key
    assert out.is_contiguous(memory_format=fmt)
    for a, b in zip(
        [out, *[v.grad for v in gpu]], [ref, *[v.grad for v in cpu]], strict=True
    ):
        err = (a.detach().cpu().float() - b.detach()).norm() / b.detach().norm()
        assert (
            err
            < {torch.float32: 1e-4, torch.float16: 0.004, torch.bfloat16: 0.03}[dtype]
        ), (dtype, volume, err)


def dropout():
    # P2.7 D-1: eager dropout runs PyTorch's Philox kernel, the one dropout inside a CUDA graph runs, so eager and
    # graphed results agree; TinyDNN's dropout stays reachable through the cuDNN API (verify_api).
    x = torch.ones(31, 103, device="cuda", requires_grad=True)
    for size in (255, 256):
        boundary = torch.ones(size, device="cuda", requires_grad=True)
        with torch.autograd.profiler.profile(use_kineto=False) as trace:
            sample = F.dropout(boundary, 0.5)
            sample.sum().backward()
        assert "tinydnn::dropout" not in {e.name for e in trace.function_events}
        torch.testing.assert_close(sample.cpu(), boundary.grad.cpu())
    before = torch.cuda.get_rng_state()
    y = F.dropout(x, 0.25)
    y.sum().backward()
    assert 0.7 < (y.detach().cpu() != 0).float().mean() < 0.8
    torch.testing.assert_close(y.cpu(), x.grad.cpu())
    assert not torch.equal(F.dropout(x, 0.25).cpu(), y.cpu())
    torch.cuda.set_rng_state(before)
    assert torch.equal(F.dropout(x, 0.25).cpu(), y.cpu())
    # eager and graphed dropout draw the same masks from the same generator state
    a = torch.randn(10000, device="cuda")
    torch.cuda.manual_seed(5)
    eager = F.dropout(F.dropout(a, 0.1), 0.1)
    torch.cuda.manual_seed(5)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        g.capture_begin()
        graphed = F.dropout(F.dropout(a, 0.1), 0.1)
        g.capture_end()
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager, graphed), "eager and graphed dropout differ"
    print("Dropout automatic dispatch and RNG replay passed")


torch.set_num_threads(2)
torch.manual_seed(291)
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    for volume in (False, True):
        convolution(dtype, volume)
print("Volumetric and transposed convolution layout and gradients passed")
dropout()
