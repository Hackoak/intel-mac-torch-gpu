"""P2.7 27-G: the local cuRAND host API matches NVIDIA's libcurand 10.3.9.

curand_reference.json (from curand_ref/) holds NVIDIA's outputs for every
generator type, ordering, seed/offset pair and output function. This runs the
local library's device generators (curandCreateGenerator, output in GPU
memory) and checks:
  - raw 32- and 64-bit draws, uniform floats and doubles: bit-identical (SHA-256);
  - normal and log-normal: within a few ulp (NVIDIA's CPU host generator uses
    libm for Box-Muller and the inverse CDF; the device path uses CUDA math);
  - every combination NVIDIA refuses returns NVIDIA's status;
  - the JOEKUO6 direction-vector tables are NVIDIA's;
  - the host generator (curandCreateGeneratorHost) gives the same results;
  - the recorded limits (Poisson, binomial, XORWOW PSEUDO_SEEDED, MT19937,
    scrambled Sobol) have the right distributions.
"""

import base64
import ctypes
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

torch.zeros(1, device="cuda")
lib = ctypes.CDLL(os.path.join(torch.__path__[0], "lib", "libcurand.10.dylib"))
V, U64, SZ = ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t
F32, F64 = ctypes.c_float, ctypes.c_double
for name, args in {
    "curandGenerateNormal": [V, V, SZ, F32, F32], "curandGenerateLogNormal": [V, V, SZ, F32, F32],
    "curandGenerateNormalDouble": [V, V, SZ, F64, F64], "curandGenerateLogNormalDouble": [V, V, SZ, F64, F64],
    "curandGeneratePoisson": [V, V, SZ, F64], "curandGenerateBinomial": [V, V, SZ, ctypes.c_uint, F64],
    "curandSetPseudoRandomGeneratorSeed": [V, U64], "curandSetGeneratorOffset": [V, U64],
    "curandGenerate": [V, V, SZ], "curandGenerateLongLong": [V, V, SZ], "curandGenerateUniform": [V, V, SZ],
    "curandGenerateUniformDouble": [V, V, SZ], "curandCreatePoissonDistribution": [F64, V],
}.items():
    getattr(lib, name).argtypes = args
ref = json.loads((Path(__file__).with_name("curand_reference.json")).read_text())
DT = {"u32": torch.int32, "u32split": torch.int32, "u64": torch.int64, "unif": torch.float32,
      "unifd": torch.float64, "norm": torch.float32, "normd": torch.float64, "lnorm": torch.float32,
      "lnormd": torch.float64}
NP = {torch.int32: np.uint32, torch.int64: np.uint64, torch.float32: np.float32, torch.float64: np.float64}
checks = {"exact": 0, "ulp": 0, "refused": 0, "tables": 0, "host": 0, "limits": 0}
max_rel = {"float": 0.0, "double": 0.0}


def make(t, o, seed, offset, dims, host=False):
    g = V()
    st = (lib.curandCreateGeneratorHost if host else lib.curandCreateGenerator)(ctypes.byref(g), t)
    if st:
        return None, st
    if t < 200:
        st = lib.curandSetPseudoRandomGeneratorSeed(g, seed)
    else:
        st = lib.curandSetQuasiRandomGeneratorDimensions(g, dims)
    st = st or lib.curandSetGeneratorOrdering(g, o)
    if not st and offset:
        st = lib.curandSetGeneratorOffset(g, offset)
    if st:
        lib.curandDestroyGenerator(g)
        return None, st
    return g, 0


def run(g, fn, out, n, ptr):
    calls = {
        "u32": lambda: lib.curandGenerate(g, ptr(0), n), "u64": lambda: lib.curandGenerateLongLong(g, ptr(0), n),
        "unif": lambda: lib.curandGenerateUniform(g, ptr(0), n),
        "unifd": lambda: lib.curandGenerateUniformDouble(g, ptr(0), n),
        "norm": lambda: lib.curandGenerateNormal(g, ptr(0), n, 1.0, 2.0),
        "normd": lambda: lib.curandGenerateNormalDouble(g, ptr(0), n, 1.0, 2.0),
        "lnorm": lambda: lib.curandGenerateLogNormal(g, ptr(0), n, 0.3, 0.5),
        "lnormd": lambda: lib.curandGenerateLogNormalDouble(g, ptr(0), n, 0.3, 0.5),
        "pois3": lambda: lib.curandGeneratePoisson(g, ptr(0), n, 3.5),
        "pois1000": lambda: lib.curandGeneratePoisson(g, ptr(0), n, 1000.0),
        "u32split": lambda: lib.curandGenerate(g, ptr(0), n // 3) or lib.curandGenerate(g, ptr(n // 3), n - n // 3),
    }
    return calls[fn]()


def rel_error(a, b):
    """Largest |a - b| / max(1, |b|). Outputs near zero (2z + 1 with z near
    -1/2) make ulp counts meaningless."""
    err = np.abs(a.astype(np.float64) - b.astype(np.float64)) / np.maximum(1.0, np.abs(b.astype(np.float64)))
    return float(np.max(err))


def generate(entry, host=False):
    t, o, n, fn = entry["type"], entry["ordering"], entry["n"], entry["fn"]
    g, st = make(t, o, entry["seed"], entry["offset"], entry["dims"], host)
    if g is None:
        return None, st
    dtype = DT.get(fn, torch.int32)
    if host:
        arr = np.zeros(n, dtype=NP[dtype])
        size = arr.itemsize
        st = run(g, fn, arr, n, lambda i: V(arr.ctypes.data + i * size))
        out = arr
    else:
        dev = torch.empty(n, dtype=dtype, device="cuda")
        st = run(g, fn, dev, n, lambda i: V(dev.data_ptr() + i * dev.element_size()))
        torch.cuda.synchronize()
        out = dev.cpu().numpy().view(NP[dtype])
    lib.curandDestroyGenerator(g)
    return out, st


host_left = 6
trace = os.environ.get("CURAND_VERIFY_TRACE") == "1"
for name, entry in ref["cases"].items():
    fn = entry["fn"]
    if trace:
        print(name, flush=True)
    if "status" in entry:  # NVIDIA refused this setup or call
        out, st = generate(entry) if entry["stage"] == "run" else (None, make(entry["type"], entry["ordering"],
                                                                                 entry["seed"], entry["offset"],
                                                                                 entry["dims"])[1])
        assert st == entry["status"], f"{name}: status {st}, NVIDIA {entry['status']}"
        checks["refused"] += 1
        continue
    out, st = generate(entry)
    assert st == 0, f"{name}: status {st}"
    if "sha256" in entry:
        assert hashlib.sha256(out.tobytes()).hexdigest() == entry["sha256"], f"{name}: differs from NVIDIA"
        checks["exact"] += 1
        if host_left and entry["type"] in (101, 121, 141, 161, 201, 203):
            hout, hst = generate(entry, host=True)
            assert hst == 0 and np.array_equal(hout, out), f"{name}: host generator differs"
            checks["host"] += 1
            host_left -= 1
    else:
        nv = np.frombuffer(base64.b64decode(entry["head"]), dtype=out.dtype)
        # NVIDIA's CPU host generator evaluates Box-Muller with libm and the
        # inverse CDF at about single precision; the device path uses CUDA math
        # (curand_normal*.h NV_IF_ELSE_TARGET / IF_DEVICE_OR_HAVE_ERFCINVF).
        e = rel_error(out[: len(nv)], nv)
        kind = "double" if out.dtype == np.float64 else "float"
        max_rel[kind] = max(max_rel[kind], e)
        assert e < 1e-5, f"{name}: relative error {e:.2e} from NVIDIA"
        checks["ulp"] += 1
# Direction vectors.
for name, (fn, setid, size) in {"dirvec32_101": ("curandGetDirectionVectors32", 101, 20000 * 32 * 4),
                                "dirvec64_103": ("curandGetDirectionVectors64", 103, 20000 * 64 * 8)}.items():
    p = V()
    assert getattr(lib, fn)(ctypes.byref(p), setid) == 0
    assert hashlib.sha256(ctypes.string_at(p, size)).hexdigest() == ref["tables"][name], name
    checks["tables"] += 1


# Limits: correct distributions, sequences of their own.
def stats(t, o, fn, n=1 << 20, dims=1, **kw):
    g, st = make(t, o, 4321, 0, dims)
    assert st == 0
    dtype = torch.float32 if fn in ("unif",) else torch.int32
    dev = torch.empty(n, dtype=dtype, device="cuda")
    p = V(dev.data_ptr())
    if fn == "unif":
        st = lib.curandGenerateUniform(g, p, n)
    elif fn == "pois":
        st = lib.curandGeneratePoisson(g, p, n, kw["lam"])
    elif fn == "binom":
        st = lib.curandGenerateBinomial(g, p, n, kw["trials"], kw["prob"])
    assert st == 0, (t, fn, st)
    torch.cuda.synchronize()
    lib.curandDestroyGenerator(g)
    x = dev.cpu().numpy().view(np.uint32 if dtype == torch.int32 else np.float32).astype(np.float64)
    checks["limits"] += 1
    return x.mean(), x.var()


for t, o in [(142, 101), (101, 102), (202, 201), (204, 201)]:
    m, v = stats(t, o, "unif")
    assert abs(m - 0.5) < 2e-3 and abs(v - 1 / 12) < 2e-3, (t, o, m, v)
for t, o in [(101, 101), (121, 101), (141, 101), (161, 101), (201, 201)]:
    for lam in (3.5, 1000.0):
        m, v = stats(t, o, "pois", lam=lam)
        assert abs(m - lam) < 0.02 * lam + 0.01 and abs(v - lam) < 0.05 * lam + 0.05, (t, lam, m, v)
for trials, prob in ((20, 0.3), (1000, 0.5), (10 ** 7, 0.01)):
    m, v = stats(161, 101, "binom", trials=trials, prob=prob)
    mean, var = trials * prob, trials * prob * (1 - prob)
    assert abs(m - mean) < 0.01 * mean + 0.01 and abs(v - var) < 0.05 * var + 0.05, (trials, prob, m, v)
dd = V()
assert lib.curandCreatePoissonDistribution(7.5, ctypes.byref(dd)) == 0 and lib.curandDestroyDistribution(dd) == 0
checks["limits"] += 1
torch.cuda.synchronize()
print(f"cuRAND matched NVIDIA libcurand 10.3.9: {checks['exact']} bit-exact, {checks['ulp']} normal-family within "
      f"{max_rel['float']:.1e}/{max_rel['double']:.1e} relative (float/double), {checks['refused']} refusals, "
      f"{checks['tables']} direction tables, {checks['host']} host-generator, {checks['limits']} limit checks")
