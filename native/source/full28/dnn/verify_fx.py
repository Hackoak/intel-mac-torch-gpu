"""Check automatic FX fusion, shared state and conservative fallbacks."""

import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.tinydnn import fuse


class Block(nn.Module):
    def __init__(self, add):
        super().__init__()
        self.bn = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()
        self.add = add

    def forward(self, x, z):
        a = self.bn(x)
        return F.relu(a + z) if self.add else self.relu(a)


torch.manual_seed(502)
torch.set_num_threads(2)
with torch.cuda.stream(torch.cuda.Stream()):
    for add in (False, True):
        model = Block(add).cuda()
        baseline = copy.deepcopy(model)
        compiled = fuse(model)
        assert set(compiled.state_dict()) == set(model.state_dict())
        assert compiled.bn.weight is model.bn.weight
        for step in range(3):
            inputs = [
                torch.randn(3, 4, 7, 11, device="cuda", requires_grad=True)
                for i in range(2)
            ]
            refs = [t.detach().clone().requires_grad_() for t in inputs]
            y = compiled(*inputs)
            assert "_SpatialReluBackward" in type(y.grad_fn).__name__
            ref = baseline(*refs)
            g = torch.randn_like(y)
            y.backward(g)
            ref.backward(g)
            for left, right in [
                (y, ref),
                *zip(
                    compiled.state_dict().values(),
                    baseline.state_dict().values(),
                    strict=True,
                ),
                *[
                    (a.grad, b.grad)
                    for a, b in zip(
                        [*inputs, *compiled.parameters()],
                        [*refs, *baseline.parameters()],
                        strict=True,
                    )
                ],
            ]:
                torch.testing.assert_close(left, right, atol=1e-4, rtol=2e-4)
            compiled.zero_grad()
            baseline.zero_grad()
        compiled.eval()
        baseline.eval()
        torch.testing.assert_close(compiled(*inputs), baseline(*refs))
        compiled.train()
        observed = []
        hook = compiled.bn.register_forward_hook(lambda *_: observed.append(True))
        compiled(*inputs)
        assert observed == [True]
        hook.remove()
        cpu = copy.deepcopy(baseline).cpu()
        torch.testing.assert_close(
            fuse(cpu)(*[a.cpu() for a in inputs]), cpu(*[a.cpu() for a in inputs])
        )

    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x):
            a = self.bn(x)
            return torch.relu(a), a

    assert "_apply" not in fuse(Branch()).code
print("FX batch normalization fusion, residual gradients, state and fallbacks passed")
