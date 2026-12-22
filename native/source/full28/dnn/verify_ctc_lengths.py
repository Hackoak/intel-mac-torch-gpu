"""Compare loss and analytical gradients across fixed and variable CTC lengths."""

import torch
from torch.nn import functional as F

torch.manual_seed(943)
torch.set_num_threads(2)
with torch.cuda.stream(torch.cuda.Stream()):
    for steps in (50, 150):
        for mode in ("fixed", "variable", "some_empty", "all_empty"):
            lengths = (
                [steps] * 64
                if mode == "fixed"
                else torch.randint(steps // 2, steps + 1, (64,)).tolist()
            )
            sizes = (
                [15] * 64 if mode == "fixed" else torch.randint(7, 16, (64,)).tolist()
            )
            if mode == "some_empty":
                sizes[::5] = [0] * len(sizes[::5])
            if mode == "all_empty":
                sizes = [0] * 64
            labels = torch.randint(1, 101, (64, 15))
            data = torch.randn(steps, 64, 101)
            x = data.double().requires_grad_()
            g = data.cuda().requires_grad_()
            ref = F.ctc_loss(x.log_softmax(2), labels, lengths, sizes, reduction="none")
            out = F.ctc_loss(
                g.log_softmax(2), labels.cuda(), lengths, sizes, reduction="none"
            )
            grad = torch.randn(64)
            ref.backward(grad.double())
            out.backward(grad.cuda())
            torch.testing.assert_close(out.cpu().double(), ref, atol=0.002, rtol=2e-5)
            torch.testing.assert_close(
                g.grad.cpu().double(), x.grad, atol=0.005, rtol=0.005
            )
print("Eight CTC length and empty-target loss and gradient checks passed")
