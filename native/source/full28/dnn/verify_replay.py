"""Check saved graph output numerically after changing the captured tensor."""

import torch

torch.manual_seed(921)
torch.set_num_threads(2)
model = torch.nn.LSTM(128, 128, 2).eval()
gpu = torch.nn.LSTM(128, 128, 2).eval()
gpu.load_state_dict(model.state_dict())
gpu = gpu.cuda()
x = torch.randn(8, 5, 128)
static = x.cuda()
with torch.no_grad():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            gpu(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output, (h, c) = gpu(static)
    for sample in (x, x.neg(), x):
        static.copy_(sample)
        graph.replay()
        torch.cuda.synchronize()
        reference, (rh, rc) = model(sample)
        for actual, expected in [(output, reference), (h, rh), (c, rc)]:
            torch.testing.assert_close(actual.cpu(), expected, atol=5e-6, rtol=2e-5)
print("LSTM graph replay matched CPU for three input updates")
