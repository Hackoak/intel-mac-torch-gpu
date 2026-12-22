"""Exercise multi-block recurrent gradients and single-plane convolution."""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_dispatch import recurrent  # noqa: E402

torch.manual_seed(92)
torch.set_num_threads(2)
for mode in ("lstm", "gru", "tanh", "relu"):
    recurrent(mode, torch.float32, False, True, 1, False, hidden=129)
for kernel in (2, 3, 7):
    x = torch.randn(2, 1, 32, 31, requires_grad=True)
    w = torch.randn(1, 1, kernel, kernel, requires_grad=True)
    gpu = [t.detach().cuda().requires_grad_() for t in [x, w]]
    y = F.conv2d(x, w, padding=1, stride=2)
    with torch.autograd.profiler.profile(use_kineto=False) as prof:
        out = F.conv2d(*gpu, padding=1, stride=2)
    assert "aten::cudnn_convolution" in {e.name for e in prof.function_events}
    grad = torch.randn_like(y)
    y.backward(grad)
    out.backward(grad.cuda())
    for a, b in [(y, out), (x.grad, gpu[0].grad), (w.grad, gpu[1].grad)]:
        torch.testing.assert_close(a, b.cpu(), rtol=1e-4, atol=3e-5)
print(
    "Four multi-block recurrent and three single-plane convolution gradient checks passed"
)

torch.manual_seed(636)
model = torch.nn.LSTM(32, 32, 2, dropout=0.5).cuda()
static = torch.randn(8, 3, 32, device="cuda")
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(3):
        model(static)
torch.cuda.current_stream().wait_stream(stream)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    result = model(static)[0]
values = []
for _ in range(3):
    graph.replay()
    values.append(result.detach().cpu())
assert all(torch.isfinite(value).all() for value in values)
assert all(not torch.equal(values[0], value) for value in values[1:])
print("LSTM dropout varied across replays with a fixed input")
