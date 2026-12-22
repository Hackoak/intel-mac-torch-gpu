"""Force a workspace allocation failure with a process-local allocator limit."""

import torch
from torch.nn import functional as F

torch.manual_seed(714)
torch.set_num_threads(2)
dev = torch.cuda.current_device()
total = torch.cuda.get_device_properties(dev).total_memory
x = torch.randn(1, 16, 128, 128, requires_grad=True)
w = torch.randn(2, 16, 9, 9, requires_grad=True) * 0.02
y = F.conv2d(x, w, padding=4)
dy = torch.randn_like(y)
dx, dw = torch.autograd.grad(y, (x, w), dy)
gx, gw = [t.detach().cuda().requires_grad_() for t in (x, w)]
grad = dy.cuda()
torch.cuda.empty_cache()
# The packed algorithm requests over 81 MiB for this shape. Leave enough
# space for outputs, gradients and allocator segment rounding on this process.
cap = torch.cuda.memory_reserved() + 32 * 1024**2
assert cap < 81 * 1024**2
start = torch.cuda.memory_stats()["num_ooms"]
try:
    torch.cuda.set_per_process_memory_fraction(cap / total, dev)
    with torch.autograd.profiler.profile(use_kineto=False) as trace:
        out = F.conv2d(gx, gw, padding=4)
        out.backward(grad)
    assert any(e.name == "aten::cudnn_convolution" for e in trace.function_events)
    assert torch.cuda.memory_stats()["num_ooms"] >= start + 2
finally:
    torch.cuda.set_per_process_memory_fraction(1.0, dev)
for a, b in [(out, y), (gx.grad, dx), (gw.grad, dw)]:
    assert (a.cpu() - b).norm() / b.norm() < 2e-5
# A subsequent allocation larger than the temporary limit must succeed.
probe = torch.empty(82 * 1024**2, device="cuda", dtype=torch.uint8)
probe.fill_(1)
torch.cuda.synchronize()
print("Convolution workspace OOM recovery and subsequent allocation passed")
