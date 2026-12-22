"""Build a plan through the bundled C++ frontend, then compare GPU and CPU."""

import ctypes as ct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_api import check, ptr  # noqa: E402

run = ct.CDLL(sys.argv[1]).run_graph
run.argtypes = [ct.c_void_p] * 5 + [ct.c_int64]
torch.manual_seed(341)
with torch.cuda.stream(torch.cuda.Stream()):
    handle = ct.c_void_p()
    check("Create", ct.byref(handle))
    try:
        check("SetStream", handle, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
        x = torch.randn(1, 1, 5, 5)
        w = torch.randn(1, 1, 3, 3)
        a, b = x.cuda(), w.cuda()
        y = torch.full((1, 1, 3, 3), float("nan"), device="cuda")
        ws = torch.empty(4096, device="cuda", dtype=torch.uint8)
        status = run(handle, ptr(a), ptr(b), ptr(y), ptr(ws), ws.nbytes)
        assert status == 0, status
        torch.testing.assert_close(y.cpu(), torch.nn.functional.conv2d(x, w))
    finally:
        check("Destroy", handle)
print("C++ frontend convolution plan passed")
