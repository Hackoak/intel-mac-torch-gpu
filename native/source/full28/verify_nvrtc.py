"""P2.7 27-H: NVRTC and the driver API calls its users make.

NVRTC compiles with the toolkit's Clang and the compiler VM's ptxas (tinyjit.h, nvrtc.c); the driver API loads and
launches the result over tinycudart (cuda_driver.c). Checked through ctypes against the libraries PyTorch loads:
version, real and virtual architectures, headers given to nvrtcCreateProgram, macros, -default-device, name
expressions for template kernels, compile errors and unknown options with their logs; module load from a cubin and
from PTX (JIT), single-input linking, cuLaunchKernel with an argument array and with a packed buffer, a launch inside a
CUDA graph capture, module globals, function attributes, occupancy and error strings. Then TorchScript's GPU fuser,
which compiles fused kernels with NVRTC and failed on its second call in every wheel up to 25.
"""

import ctypes
import os
import tempfile

# A fresh cache: every compile below really runs Clang and the compiler VM's ptxas (a warm cache would pass on a
# broken toolchain). tinyjit reads TINYJIT_CACHE once, on the first compile.
os.environ["TINYJIT_CACHE"] = tempfile.mkdtemp(prefix="tinyjit-verify-")

import torch

checks = 0


def check(cond, what):
    global checks
    checks += 1
    assert cond, what


torch.cuda.init()
lib = os.path.join(os.path.dirname(torch.__file__), "lib")
nv = ctypes.CDLL(os.path.join(lib, "libnvrtc.12.dylib"))
cu = ctypes.CDLL(os.path.join(lib, "libcuda.1.dylib"))
P = ctypes.c_void_p


def nvrtc_compile(src, opts, headers=(), exprs=()):
    prog = P()
    hs = (ctypes.c_char_p * max(1, len(headers)))(*[h[1].encode() for h in headers])
    hn = (ctypes.c_char_p * max(1, len(headers)))(*[h[0].encode() for h in headers])
    r = nv.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"t.cu", len(headers), hs if headers else None,
                              hn if headers else None)
    assert r == 0, r
    for e in exprs:
        assert nv.nvrtcAddNameExpression(prog, e.encode()) == 0
    o = (ctypes.c_char_p * max(1, len(opts)))(*[x.encode() for x in opts])
    rc = nv.nvrtcCompileProgram(prog, len(opts), o)
    n = ctypes.c_size_t()
    nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, log)
    return prog, rc, log.value.decode(errors="replace")


def blob(prog, kind):
    n = ctypes.c_size_t()
    getattr(nv, f"nvrtcGet{kind}Size")(prog, ctypes.byref(n))
    b = ctypes.create_string_buffer(n.value)
    r = getattr(nv, f"nvrtcGet{kind}")(prog, b) if n.value else -1
    return b.raw[: n.value], r


major, minor = ctypes.c_int(), ctypes.c_int()
nv.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
check((major.value, minor.value) == (12, 8), "nvrtcVersion 12.8")

SAXPY = r'''
#include "consts.h"
extern "C" __global__ void saxpy(float a, const float *x, float *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i] + OFFSET + EXTRA;
}
__device__ int counter;
extern "C" __global__ void bump(int k) { atomicAdd(&counter, k); }
'''
prog, rc, log = nvrtc_compile(SAXPY, ["--gpu-architecture=sm_86", "-DEXTRA=0.5f", "--std=c++17", "-lineinfo"],
                              headers=[("consts.h", "#define OFFSET 1.0f\n")])
check(rc == 0, f"compile to sm_86: {log}")
cubin, r = blob(prog, "CUBIN")
check(r == 0 and cubin[:4] == b"\x7fELF", "a cubin for sm_86")
ptx, r = blob(prog, "PTX")
check(r == 0 and b".entry saxpy" in ptx, "the PTX alongside it")

# driver: load, look up, launch
mod, fn, bump = P(), P(), P()
check(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin)) == 0, "cuModuleLoadData(cubin)")
check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"saxpy") == 0, "cuModuleGetFunction")
check(cu.cuModuleGetFunction(ctypes.byref(bump), mod, b"bump") == 0, "second kernel")
missing = P()
check(cu.cuModuleGetFunction(ctypes.byref(missing), mod, b"nope") == 500, "a missing kernel is CUDA_ERROR_NOT_FOUND")
s = ctypes.c_char_p()
cu.cuGetErrorString(500, ctypes.byref(s))
check(s.value == b"named symbol not found", "cuGetErrorString")

n = 100003
x = torch.randn(n, device="cuda"); y = torch.randn(n, device="cuda"); y0 = y.clone()
a = ctypes.c_float(2.5); xp = P(x.data_ptr()); yp = P(y.data_ptr()); nn = ctypes.c_int(n)
args = (P * 4)(*[ctypes.cast(ctypes.byref(v), P) for v in (a, xp, yp, nn)])
stream = P(torch.cuda.current_stream().cuda_stream)
r = cu.cuLaunchKernel(fn, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, args, None)
torch.cuda.synchronize()
check(r == 0 and torch.allclose(y, 2.5 * x + y0 + 1.5, atol=1e-5), f"cuLaunchKernel with kernelParams ({r})")

# packed buffer (CU_LAUNCH_PARAM_BUFFER_POINTER = 1, _SIZE = 2, _END = 0); saxpy's layout: f32 @0, ptr @8, ptr @16, i32 @24
buf = (ctypes.c_char * 32)()
ctypes.memmove(ctypes.addressof(buf), ctypes.byref(ctypes.c_float(1.0)), 4)
ctypes.memmove(ctypes.addressof(buf) + 8, ctypes.byref(P(x.data_ptr())), 8)
ctypes.memmove(ctypes.addressof(buf) + 16, ctypes.byref(P(y.data_ptr())), 8)
ctypes.memmove(ctypes.addressof(buf) + 24, ctypes.byref(ctypes.c_int(n)), 4)
size = ctypes.c_size_t(28)
y1 = y.clone()
extra = (P * 5)(P(1), ctypes.cast(buf, P), P(2), ctypes.cast(ctypes.byref(size), P), P(0))
r = cu.cuLaunchKernel(fn, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, None, extra)
torch.cuda.synchronize()
check(r == 0 and torch.allclose(y, x + y1 + 1.5, atol=1e-5), f"cuLaunchKernel with a packed parameter buffer ({r})")

# module global and attributes
gp, gsz = ctypes.c_uint64(), ctypes.c_size_t()
check(cu.cuModuleGetGlobal_v2(ctypes.byref(gp), ctypes.byref(gsz), mod, b"counter") == 0 and gsz.value == 4,
      "cuModuleGetGlobal")
zero = ctypes.c_int(0)
cu.cuMemcpyHtoD_v2(gp, ctypes.byref(zero), ctypes.c_size_t(4))
k = ctypes.c_int(3)
bargs = (P * 1)(ctypes.cast(ctypes.byref(k), P))
cu.cuLaunchKernel(bump, 4, 1, 1, 64, 1, 1, 0, stream, bargs, None)
torch.cuda.synchronize()
out = ctypes.c_int()
cu.cuMemcpyDtoH_v2(ctypes.byref(out), gp, ctypes.c_size_t(4))
check(out.value == 3 * 256, f"kernel wrote the module global ({out.value})")
regs, maxt, occ = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
cu.cuFuncGetAttribute(ctypes.byref(regs), 4, fn)      # CU_FUNC_ATTRIBUTE_NUM_REGS
cu.cuFuncGetAttribute(ctypes.byref(maxt), 0, fn)      # MAX_THREADS_PER_BLOCK
cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(occ), fn, 256, ctypes.c_size_t(0))
check(regs.value > 0 and maxt.value >= 256 and 1 <= occ.value <= 16,
      f"function attributes and occupancy ({regs.value} regs, {maxt.value} threads, {occ.value} blocks/SM)")

# a driver-API launch inside a CUDA graph capture is recorded and replayed
cs = torch.cuda.Stream(); cs.wait_stream(torch.cuda.current_stream())
z = torch.zeros(n, device="cuda"); ones = torch.ones(n, device="cuda")
zp, op_ = P(z.data_ptr()), P(ones.data_ptr()); one = ctypes.c_float(1.0)
gargs = (P * 4)(*[ctypes.cast(ctypes.byref(v), P) for v in (one, op_, zp, nn)])
g = torch.cuda.CUDAGraph()
with torch.cuda.stream(cs):
    g.capture_begin()
    r = cu.cuLaunchKernel(fn, (n + 255) // 256, 1, 1, 256, 1, 1, 0, P(cs.cuda_stream), gargs, None)
    g.capture_end()
torch.cuda.synchronize()
check(r == 0 and float(z.abs().sum()) == 0.0, "captured driver launch did not run during capture")
g.replay(); g.replay(); torch.cuda.synchronize()
check(torch.allclose(z, torch.full_like(z, 5.0)), "captured driver launch replays (two replays: 2 * (1 + 1.5))")

# virtual architecture: PTX only, JIT-compiled by cuModuleLoadData; linking one PTX input
prog2, rc, log = nvrtc_compile(SAXPY, ["--gpu-architecture=compute_86", "-DEXTRA=0.0f"],
                               headers=[("consts.h", "#define OFFSET 0.0f\n")])
check(rc == 0, f"compile to compute_86: {log}")
n0 = ctypes.c_size_t(1)
nv.nvrtcGetCUBINSize(prog2, ctypes.byref(n0))
check(n0.value == 0, "no cubin for a virtual architecture")
ptx2, _ = blob(prog2, "PTX")
mod2, fn2 = P(), P()
check(cu.cuModuleLoadData(ctypes.byref(mod2), ctypes.c_char_p(ptx2)) == 0, "cuModuleLoadData(PTX) through ptxas")
check(cu.cuModuleGetFunction(ctypes.byref(fn2), mod2, b"saxpy") == 0, "function from the JIT-compiled module")
state, lcubin, lsize, mod3 = P(), P(), ctypes.c_size_t(), P()
cu.cuLinkCreate_v2(0, None, None, ctypes.byref(state))
check(cu.cuLinkAddData_v2(state, 1, ctypes.c_char_p(ptx2), ctypes.c_size_t(len(ptx2)), b"t", 0, None, None) == 0,
      "cuLinkAddData(PTX)")
check(cu.cuLinkComplete(state, ctypes.byref(lcubin), ctypes.byref(lsize)) == 0 and lsize.value > 0, "cuLinkComplete")
check(cu.cuModuleLoadData(ctypes.byref(mod3), lcubin) == 0, "load the linked image")
cu.cuLinkDestroy(state)
for m_ in (mod, mod2, mod3):
    check(cu.cuModuleUnload(m_) == 0, "cuModuleUnload")

# name expressions, -default-device, errors
TEMPL = r'''
float twice(float v) { return 2 * v; }        // a device function only through -default-device
namespace k { template <typename T> __global__ void scale(T *p, T s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] = (T)twice((float)(p[i] * s)); } }
'''
prog3, rc, log = nvrtc_compile(TEMPL, ["-default-device", "-arch=sm_86"], exprs=["k::scale<float>", "&k::scale<double>"])
check(rc == 0, f"-default-device and template kernels: {log}")
lo = ctypes.c_char_p()
check(nv.nvrtcGetLoweredName(prog3, b"k::scale<float>", ctypes.byref(lo)) == 0 and lo.value == b"_ZN1k5scaleIfEEvPT_S1_i",
      f"lowered name for k::scale<float> ({lo.value})")
check(nv.nvrtcGetLoweredName(prog3, b"&k::scale<double>", ctypes.byref(lo)) == 0 and lo.value == b"_ZN1k5scaleIdEEvPT_S1_i",
      f"lowered name for &k::scale<double> ({lo.value})")
prog4, rc, log = nvrtc_compile("__global__ void broken( { }", ["-arch=sm_86"])
check(rc == 6 and "error" in log, "a compile error reports NVRTC_ERROR_COMPILATION with the compiler's log")
prog5, rc, log = nvrtc_compile("__global__ void ok() {}", ["--no-such-option"])
check(rc == 5 and "--no-such-option" in log, "an unknown option is NVRTC_ERROR_INVALID_OPTION, named in the log")
for p_ in (prog, prog2, prog3, prog4, prog5):
    nv.nvrtcDestroyProgram(ctypes.byref(p_))

# TorchScript's GPU fuser
@torch.jit.script
def fused(a, b):
    return (a * b + 1.0).relu() * 2.0 - b.sigmoid()


for dtype in (torch.float32, torch.float16):
    a_ = torch.randn(65536, device="cuda", dtype=dtype); b_ = torch.randn(65536, device="cuda", dtype=dtype)
    want = ((a_.float() * b_.float() + 1.0).relu() * 2.0 - b_.float().sigmoid())
    for i in range(4):
        out_ = fused(a_, b_)
    torch.cuda.synchronize()
    graph = str(torch.jit.last_executed_optimized_graph())
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    check("TensorExprGroup" in graph, f"TorchScript fused the {dtype} graph")
    check(torch.allclose(out_.float(), want, atol=tol, rtol=tol), f"fused {dtype} result after 4 calls")

print(f"NVRTC and driver API: {checks} checks passed")
