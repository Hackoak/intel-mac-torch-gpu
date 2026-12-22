"""Exercise dense layouts and dropout on the forced backend across graph replays."""

from itertools import permutations

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.set_num_threads(2)
torch.manual_seed(235)
stream = torch.cuda.Stream()
with sdpa_kernel(SDPBackend.CUDNN_ATTENTION), torch.cuda.stream(stream):
    for order in permutations(range(4)):
        shape = [2, 3, 11, 32]
        q = torch.randn(
            [shape[i] for i in order], device="cuda", dtype=torch.bfloat16
        ).permute([order.index(i) for i in range(4)])
        y = F.scaled_dot_product_attention(q, q, q)
        assert y.stride() == q.stride(), (order, y.stride(), q.stride())
        x = q.float().cpu()
        ref = (x @ x.transpose(-1, -2) / 32**0.5).softmax(-1) @ x
        torch.testing.assert_close(y.cpu().float(), ref, rtol=0.01, atol=0.01)
    print("24 attention query layouts preserved")
    x = torch.randn(2, 3, 13, 32, device="cuda")
    v = torch.eye(13, device="cuda").expand(2, 3, 13, 13).contiguous()

    def run():
        return F.scaled_dot_product_attention(x, x, v, dropout_p=0.25)

    for _ in range(3):
        run()
    stream.synchronize()

with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = run()
    state = torch.cuda.get_rng_state()
    eager = [run().cpu() for _ in range(3)]
    torch.cuda.set_rng_state(state)
    for ref in eager:
        graph.replay()
        torch.testing.assert_close(output.cpu(), ref, rtol=0, atol=0)
    assert not torch.equal(eager[0], eager[1])
print("Attention dropout graph replay matched three eager RNG steps")
