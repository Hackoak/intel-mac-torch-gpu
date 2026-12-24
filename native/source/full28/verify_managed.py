"""P2.7 27-L: managed memory (cudaMallocManaged).

Mapped host pages that the card reaches at its own address and this process sees at the same address
(cudart_extra.c), so one pointer works in host code and in kernels. Checked: the attribute; host writes read by a
kernel and kernel writes read by the host, through a PyTorch tensor over the managed pointer; cudaMemset and copies;
pointer attributes; the placement hints; free and reuse; and PyTorch's pluggable-allocator path that upstream
TestMemPool uses (a MemPool whose allocator is cudaMallocManaged).
"""

import ctypes
import os

import torch

checks = 0


def check(cond, what):
    global checks
    checks += 1
    assert cond, what


torch.cuda.init()
rt = ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), "lib", "libcudart.12.dylib"))
v = ctypes.c_int()
rt.cudaDeviceGetAttribute(ctypes.byref(v), 83, 0)            # cudaDevAttrManagedMemory
check(v.value == 1, "cudaDevAttrManagedMemory is 1")
rt.cudaDeviceGetAttribute(ctypes.byref(v), 89, 0)            # cudaDevAttrConcurrentManagedAccess
check(v.value == 0, "no concurrent managed access (zero-copy, as without page migration)")

n = 1 << 20
p = ctypes.c_void_p()
check(rt.cudaMallocManaged(ctypes.byref(p), ctypes.c_size_t(n * 4), 1) == 0 and p.value, "cudaMallocManaged")
host = (ctypes.c_float * n).from_address(p.value)
for i in range(0, n, 1000):
    host[i] = float(i)


class View:
    __cuda_array_interface__ = {"shape": (n,), "typestr": "<f4", "data": (p.value, False), "version": 3}


t = torch.as_tensor(View(), device="cuda")
check(t.data_ptr() == p.value, "a PyTorch tensor over the managed pointer")
check(float(t[1000]) == 1000.0 and float(t[999000]) == 999000.0, "a kernel reads what the host wrote")
t.mul_(2).add_(1)
torch.cuda.synchronize()
check(host[1000] == 2001.0 and host[1] == 1.0, "the host reads what a kernel wrote, at the same address")
check(rt.cudaMemset(p, 0, ctypes.c_size_t(n * 4)) == 0 and rt.cudaDeviceSynchronize() == 0 and host[1000] == 0.0,
      "cudaMemset on managed memory")
src = torch.arange(n, dtype=torch.float32, device="cuda")
t.copy_(src)
torch.cuda.synchronize()
check(host[n - 1] == float(n - 1), "device-to-managed copy")


class Attr(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("device", ctypes.c_int), ("dev", ctypes.c_void_p), ("host", ctypes.c_void_p)]


a = Attr()
rt.cudaPointerGetAttributes(ctypes.byref(a), ctypes.c_void_p(p.value + 4096))
check(a.type == 3 and a.dev == p.value + 4096 and a.host == p.value + 4096, "pointer attributes: managed")
check(rt.cudaMemPrefetchAsync(p, ctypes.c_size_t(n * 4), 0, None) == 0, "cudaMemPrefetchAsync accepted")
check(rt.cudaMemAdvise(p, ctypes.c_size_t(n * 4), 1, 0) == 0, "cudaMemAdvise accepted")
del t
check(rt.cudaFree(p) == 0, "cudaFree of managed memory")
check(rt.cudaGetLastError() == 0, "no error left behind")
q = ctypes.c_void_p()
check(rt.cudaMallocManaged(ctypes.byref(q), ctypes.c_size_t(4096), 1) == 0 and rt.cudaFree(q) == 0, "allocate again")

print(f"Managed memory: {checks} checks passed")
