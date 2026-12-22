"""Check the wheel's node enumeration and relaxed allocation lifetime."""

import ctypes as C
from pathlib import Path

import torch

lib = C.CDLL(str(Path(torch.__file__).parent / "lib/libcudart.12.dylib"))
ptr = C.c_void_p
ref = C.byref


def call(name, *args):
    status = getattr(lib, "cuda" + name)(*args)
    assert status == 0, (name, status)


stream = torch.cuda.Stream()
x = torch.zeros(64, device="cuda")
y = torch.empty_like(x)
s = ptr(stream.cuda_stream)
with torch.cuda.stream(stream):
    x.add_(1)
    stream.synchronize()
    graph, ex, buf = ptr(), ptr(), ptr()
    call("StreamBeginCapture", s, 0)
    mode = C.c_int(2)
    call("ThreadExchangeStreamCaptureMode", ref(mode))
    try:
        blocks = [ptr() for _ in range(256)]
        for block in blocks:
            call("Malloc", ref(block), C.c_size_t(4096))
        call("Malloc", ref(buf), C.c_size_t(4096))
    finally:
        call("ThreadExchangeStreamCaptureMode", ref(mode))
    call("MemsetAsync", buf, 0, C.c_size_t(4096), s)
    x.add_(1)
    call("MemcpyAsync", ptr(y.data_ptr()), ptr(x.data_ptr()), C.c_size_t(256), 3, s)
    call("StreamEndCapture", s, ref(graph))
    count = C.c_size_t()
    call("GraphGetNodes", graph, None, ref(count))
    assert count.value >= 3, count.value
    n = count.value
    nodes = (ptr * (n + 1))()
    nodes[n] = 1
    count.value = n + 1
    call("GraphGetNodes", graph, nodes, ref(count))
    assert count.value == n and not nodes[n]
    kinds = set()
    for node in nodes[:n]:
        kind = C.c_int(-1)
        call("GraphNodeGetType", ptr(node), ref(kind))
        kinds.add(kind.value)
    assert {0, 1, 2} <= kinds, kinds
    call("GraphInstantiate", ref(ex), graph, C.c_ulonglong(0))
    call("GraphDestroy", graph)
    call("GraphLaunch", ex, s)
    stream.synchronize()
    torch.testing.assert_close(y.cpu(), torch.full((64,), 2.0))
    call("Free", buf)
    assert lib.cudaGraphLaunch(ex, s) == 17
    lib.cudaGetLastError()
    call("GraphExecDestroy", ex)
    for block in blocks:
        call("Free", block)
print("257 captured allocations survived graph destruction and replay")
print("Graph node types, replay and stale allocation rejection passed")
