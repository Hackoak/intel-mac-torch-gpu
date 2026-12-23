"""P2.7 27-A: stream-ordered allocation and memory pools.

Part 1 drives the runtime directly (ctypes on the libcudart PyTorch loaded):
the pool attribute, same-stream reuse, cross-stream reuse only after the
freeing stream's work completes, trimming, attributes and high-water marks,
created pools and cudaMallocFromPoolAsync. Part 2 runs PyTorch with
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync in a subprocess: results equal
the native allocator's, streams, memory statistics, empty_cache, and CUDA graph
capture and replay.
"""

import ctypes
import os
import subprocess
import sys

if os.environ.get("MEMPOOL_CHILD") == "1":
    import torch

    assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
    torch.manual_seed(0)
    x = torch.randn(512, 512, device="cuda")
    w = torch.randn(512, 512, device="cuda", requires_grad=True)
    for _ in range(5):  # a small training loop: many short-lived tensors
        loss = torch.relu(x @ w).square().mean()
        loss.backward()
        with torch.no_grad():
            w -= 0.01 * w.grad
            w.grad = None
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(s1):
        a = torch.ones(1 << 20, device="cuda") * 3
    s2.wait_stream(s1)
    with torch.cuda.stream(s2):
        b = a * 2
        a.record_stream(s2)
    del a
    torch.cuda.synchronize()
    assert float(b[0]) == 6.0
    stats = torch.cuda.memory_stats()
    assert torch.cuda.memory_reserved() > 0 and torch.cuda.memory_allocated() > 0
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_reserved()
    del b, x, loss
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() <= before
    # Graph capture and replay on the async backend.
    static_in = torch.randn(1024, device="cuda")
    g = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            static_out = (static_in * 2).sin() + 1
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(g):
        static_out = (static_in * 2).sin() + 1
    for k in range(3):
        static_in.copy_(torch.full((1024,), float(k), device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.allclose(static_out, torch.full((1024,), float(k) * 2, device="cuda").sin() + 1)
    print("CHILD", float(w.sum()), len(stats))
    sys.exit(0)

import torch

torch.zeros(1, device="cuda")
lib = ctypes.CDLL(os.path.join(torch.__path__[0], "lib", "libcudart.12.dylib"))
V, SZ, U64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64
checks = 0


def ok(st, what):
    global checks
    assert st == 0, f"{what}: cudaError {st}"
    checks += 1


attr = ctypes.c_int()
ok(lib.cudaDeviceGetAttribute(ctypes.byref(attr), 115, 0), "cudaDevAttrMemoryPoolsSupported")
assert attr.value == 1
pool = V()
ok(lib.cudaDeviceGetDefaultMemPool(ctypes.byref(pool), 0), "default pool")
s1, s2 = V(), V()
ok(lib.cudaStreamCreate(ctypes.byref(s1)), "stream")
ok(lib.cudaStreamCreate(ctypes.byref(s2)), "stream")
p1, p2, p3 = V(), V(), V()
ok(lib.cudaMallocAsync(ctypes.byref(p1), SZ(1 << 20), s1), "malloc")
ok(lib.cudaFreeAsync(p1, s1), "free")
ok(lib.cudaMallocAsync(ctypes.byref(p2), SZ(1 << 20), s1), "same-stream malloc")
assert p2.value == p1.value, "same-stream reuse"
checks += 1
# Cross-stream: a block freed behind unfinished work is not handed to another stream.
big = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()
ok(lib.cudaMemsetAsync(V(big.data_ptr()), 1, SZ(64 << 20), s1), "memset")
ok(lib.cudaFreeAsync(p2, s1), "free behind work")
ok(lib.cudaMallocAsync(ctypes.byref(p3), SZ(1 << 20), s2), "other-stream malloc")
if lib.cudaStreamQuery(s1) != 0:  # still busy: the block must not be reused yet
    assert p3.value != p2.value, "cross-stream reuse before the free completed"
ok(lib.cudaStreamSynchronize(s1), "sync")
p4 = V()
ok(lib.cudaFreeAsync(p3, s2), "free")
ok(lib.cudaStreamSynchronize(s2), "sync")
ok(lib.cudaMallocAsync(ctypes.byref(p4), SZ(1 << 20), s2), "malloc after completion")
assert p4.value in (p2.value, p3.value), "reuse after completion"
checks += 1
used, reserved, high = U64(), U64(), U64()
ok(lib.cudaMemPoolGetAttribute(pool, 7, ctypes.byref(used)), "used")  # UsedMemCurrent
ok(lib.cudaMemPoolGetAttribute(pool, 5, ctypes.byref(reserved)), "reserved")  # ReservedMemCurrent
assert used.value >= 1 << 20 and reserved.value >= used.value
ok(lib.cudaFreeAsync(p4, s2), "free")
ok(lib.cudaStreamSynchronize(s2), "sync")
ok(lib.cudaMemPoolTrimTo(pool, SZ(0)), "trim")
ok(lib.cudaMemPoolGetAttribute(pool, 5, ctypes.byref(reserved)), "reserved after trim")
assert reserved.value == 0, reserved.value
zero = U64(0)
ok(lib.cudaMemPoolSetAttribute(pool, 6, ctypes.byref(zero)), "reset reserved high")
ok(lib.cudaMemPoolGetAttribute(pool, 6, ctypes.byref(high)), "reserved high")
assert high.value == 0
threshold = U64(1 << 30)
ok(lib.cudaMemPoolSetAttribute(pool, 4, ctypes.byref(threshold)), "release threshold")
# A created pool and cudaMallocFromPoolAsync.


class Props(ctypes.Structure):
    _fields_ = [("allocType", ctypes.c_int), ("handleTypes", ctypes.c_int), ("loc_type", ctypes.c_int),
                ("loc_id", ctypes.c_int), ("win32", V), ("maxSize", SZ), ("usage", ctypes.c_ushort),
                ("reserved", ctypes.c_ubyte * 54)]


props = Props(allocType=1, handleTypes=0, loc_type=1, loc_id=0)
mine, q = V(), V()
ok(lib.cudaMemPoolCreate(ctypes.byref(mine), ctypes.byref(props)), "pool create")
ok(lib.cudaMallocFromPoolAsync(ctypes.byref(q), SZ(4096), mine, s1), "malloc from pool")
ok(lib.cudaMemsetAsync(q, 7, SZ(4096), s1), "use")
ok(lib.cudaFreeAsync(q, s1), "free to created pool")
ok(lib.cudaStreamSynchronize(s1), "sync")
ok(lib.cudaMemPoolDestroy(mine), "pool destroy")
# Part 2: PyTorch on the cudaMallocAsync backend.
env = dict(os.environ, MEMPOOL_CHILD="1", PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync")
child = subprocess.run([sys.executable, "-I", __file__], env=env, capture_output=True, text=True, timeout=600)
line = [s for s in child.stdout.splitlines() if s.startswith("CHILD")]
assert child.returncode == 0 and line, child.stdout[-2000:] + child.stderr[-2000:]
# Same training result as the native allocator.
torch.manual_seed(0)
x = torch.randn(512, 512, device="cuda")
w = torch.randn(512, 512, device="cuda", requires_grad=True)
for _ in range(5):
    loss = torch.relu(x @ w).square().mean()
    loss.backward()
    with torch.no_grad():
        w -= 0.01 * w.grad
        w.grad = None
assert abs(float(w.sum()) - float(line[0].split()[1])) < 1e-3, (float(w.sum()), line[0])
checks += 1
print(f"Stream-ordered allocation: {checks} runtime checks and the cudaMallocAsync backend passed")
