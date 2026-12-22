"""Compare packed and projected ATen CUDA dispatch with independent CPU training."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

torch.manual_seed(1936)
torch.set_num_threads(2)


def check(cls, packed=True, projection=0, bias=True, dtype=torch.float):
    opts = {"proj_size": projection} if cls == nn.LSTM else {}
    model = cls(
        4, 7, num_layers=2, bias=bias, batch_first=True, bidirectional=True, **opts
    )
    gpu = deepcopy(model).to("cuda", dtype)
    model.to(dtype).float()
    # Unsorted lengths and a tie exercise permutation and bucket handling.
    lengths = [2, 5, 2, 4]
    values = [torch.randn(4, 5, 4), torch.randn(4, 4, projection or 7)]
    if cls == nn.LSTM:
        values.append(torch.randn(4, 4, 7))

    def run(net, dev):
        args = [
            v.detach()
            .to(dtype)
            .to(dev, dtype if dev == "cuda" else torch.float)
            .requires_grad_()
            for v in values
        ]
        x = args[0]
        if packed:
            x = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        y, state = net(x, tuple(args[1:]) if cls == nn.LSTM else args[1])
        if packed:
            y, ls = pad_packed_sequence(y, batch_first=True)
            assert ls.tolist() == lengths
        results = [y, *state] if cls == nn.LSTM else [y, state]
        sum(t.float().square().sum() for t in results).backward()
        return [*results, *[t.grad for t in args], *[p.grad for p in net.parameters()]]

    expected = run(model, "cpu")
    with torch.autograd.profiler.profile(use_kineto=False) as trace:
        actual = run(gpu, "cuda")
    names = {e.name for e in trace.function_events}
    assert {"aten::_cudnn_rnn", "aten::_cudnn_rnn_backward"} <= names
    tol = {torch.float: 4e-5, torch.half: 0.008, torch.bfloat16: 0.045}[dtype]
    for left, right in zip(actual, expected, strict=True):
        assert left is not None and right is not None
        torch.testing.assert_close(left.cpu().float(), right, atol=tol, rtol=tol)


with torch.cuda.stream(torch.cuda.Stream()):
    for cls in [nn.RNN, nn.GRU, nn.LSTM]:
        check(cls)
        check(cls, bias=False)
    for packed in [False, True]:
        check(nn.LSTM, packed, 3)
        check(nn.LSTM, packed, 3, bias=False)
    check(nn.GRU, dtype=torch.half)
    check(nn.LSTM, dtype=torch.bfloat16)
print("Packed RNN and projected LSTM native dispatch and gradients passed")
