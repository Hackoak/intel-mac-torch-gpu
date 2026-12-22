"""Verify captured memory across executable updates and ordered cross-thread frees."""

import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

lib = C.CDLL(str(Path(torch.__file__).parent / "lib/libcudart.12.dylib"))
ptr = C.c_void_p
ref = C.byref
size = C.c_size_t(4096)


def call(name, *args):
    status = getattr(lib, "cuda" + name)(*args)
    assert status == 0, (name, status)


def record(stream, value):
    graph, buf = ptr(), ptr()
    call("StreamBeginCapture", stream, 2)
    mode = C.c_int(2)
    call("ThreadExchangeStreamCaptureMode", ref(mode))
    try:
        call("Malloc", ref(buf), size)
    finally:
        call("ThreadExchangeStreamCaptureMode", ref(mode))
    call("MemsetAsync", buf, value, size, stream)
    call("StreamEndCapture", stream, ref(graph))
    return graph, buf


stream = torch.cuda.Stream()
s = ptr(stream.cuda_stream)
ex = ptr()
host = C.create_string_buffer(size.value)
with ThreadPoolExecutor(max_workers=1) as worker:
    old = None
    for value in (21, 42, 63):
        graph, buf = record(s, value)
        if old is None:
            call("GraphInstantiate", ref(ex), graph, C.c_ulonglong(0))
        else:
            call("GraphExecUpdate", ex, graph, None)
        call("GraphDestroy", graph)
        if old is not None:
            worker.submit(call, "Free", old).result()
        call("GraphLaunch", ex, s)
        stream.synchronize()
        call("Memcpy", host, buf, size, 2)
        assert host.raw == bytes([value]) * size.value
        old = buf
    worker.submit(call, "Free", old).result()
    assert lib.cudaGraphLaunch(ex, s) == 17
    lib.cudaGetLastError()
    call("GraphExecDestroy", ex)
print("Graph updates, ordered cross-thread frees and stale replay rejection passed")
