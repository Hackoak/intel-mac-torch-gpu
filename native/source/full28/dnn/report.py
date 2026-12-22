"""Validate the complete local suite log and record wheel-specific measurements."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

native = Path(__file__).resolve().parents[3]
work = native / "build/cache/torch28-full/dnn"
clean = bool(os.environ.get("TINYDNN_TEST_ROOT"))
if clean:
    work = Path(os.environ["TINYDNN_TEST_ROOT"])
lines = (work / "suite.log").read_text().splitlines()
extensions = [
    "TinyDNN 0.6.0 identity and CUDA 12.8 build metadata passed",
    "Descriptor, algorithm and activation checks passed",
    "Extended batch normalization checks passed",
    "Spatial transformer checks passed",
    "CTC host and device metadata checks passed",
    "Dropout gradient and checkpoint replay passed",
    *(f"Recurrent cell passed {i}" for i in range(4)),
    "Convolution graph execution and replay passed",
    "C++ frontend convolution plan passed",
    "Graph scheduling, broadcast, heuristics and invalid dependency checks passed",
    "Stacked and bidirectional recurrent dispatch passed",
    "Packed and projected LSTM fallback passed",
    "Spatial dispatch passed",
    "CTC dispatch passed",
    "Volumetric and transposed convolution layout and gradients passed",
    "Dropout automatic dispatch and RNG replay passed",
]
if clean:
    extensions.extend(
        [
            "Convolution graph input and filter gradients passed",
            "Eight INT8 max pooling layout and ceil mode checks passed",
            "Dynamic convolution graph specialization and cache rejection passed",
            "LSTM graph replay matched CPU for three input updates",
            "18 native fused attention forward and backward checks passed",
            "15 grouped attention, mask, dropout and unequal width checks passed",
            "Six nested attention gradient checks and packed QKV inference passed",
            "Independent key and value head groups and singleton transpose gradients passed",
            "Masked 157 by 6404 and width 256 long attention gradients passed",
            "Trainable bias, deterministic backward and wide attention fallback passed",
            "24 attention query layouts preserved",
            "Direct grouped convolution, scaling and workspace-aware search passed",
            "24 tiled FFT and Winograd convolution forward and gradient checks passed",
            "100-operation reverse graph with 101 external tensors passed",
            "257 captured allocations survived graph destruction and replay",
            "FX batch normalization fusion, residual gradients, state and fallbacks passed",
            "Packed RNN and projected LSTM native dispatch and gradients passed",
            "12 fused spatial normalization forward and backward checks passed",
            "Complex64 channels-last real decomposition and gradients passed",
            "Eight CTC length and empty-target loss and gradient checks passed",
            "Convolution workspace OOM recovery and subsequent allocation passed",
            "24 zero-workspace convolution layout and gradient checks passed",
            "24 grouped convolution mixed layout forward and gradient checks passed",
            "Attention dropout graph replay matched three eager RNG steps",
            "Batched matmul, stable softmax, reductions and activation graphs passed",
            "Graph node types, replay and stale allocation rejection passed",
        ]
    )
for check in extensions:
    assert check in lines, check
ops, cifar = [json.loads(s) for s in lines if s.startswith("{")]
assert len(ops["conv"]) == 48 and len(ops["norm"]) == 6
assert sum(r["selected"] for r in ops["conv"]) == 21
assert sum(r["direct"] is not None for r in ops["conv"]) == 24
assert cifar["True"]["agreement"] == 10000 and cifar["True"]["max_error"] < 1e-4
assert any(s.startswith("Native API passed") for s in lines)
assert "Fallback checks passed" in lines
assert "32 passed, 0 failed" in lines and "FFT sweep: 40 passed, 0 failed" in lines
assert lines.count("ALL PASS") == 3 and not any(s.startswith("FAIL") for s in lines)
passed = [s for s in lines if s.startswith("PASS ")]
assert len(passed) == 73 and passed[-1].startswith("PASS load_inline")
build = os.environ.get("TINYDNN_BUILD", "28")  # matches clean_package.sh
(wheel,) = (work / "dist").glob(f"*-{build}tinydnn-*.whl" if clean else "*-7tinydnn-*.whl")
with wheel.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
(install,) = (work / "venv/lib").glob("python*/site-packages/torch/lib")
with zipfile.ZipFile(wheel) as archive:
    if clean:
        assert (
            archive.read("torch/tinydnn.py")
            == (install.parent / "tinydnn.py").read_bytes()
            == Path("tinydnn.py").read_bytes()
        )
    for name in [
        "libtinycudnn.dylib",
        "libcudart.12.dylib",
        "libtorch_cpu.dylib",
        "libtorch_cuda.dylib",
        "libtorch_python.dylib",
    ]:
        with (
            archive.open("torch/lib/" + name) as member,
            (install / name).open("rb") as local,
        ):
            assert (
                hashlib.file_digest(member, "sha256").digest()
                == hashlib.file_digest(local, "sha256").digest()
            ), name
if clean:  # P2.7: the CUDA libraries in the wheel are the toolkit build the verifiers ran against
    toolkit = native / "build/cache/toolchain/cudapath/lib"
    with zipfile.ZipFile(wheel) as archive:
        for name in ["libcusparse.12.dylib", "libcusolver.11.dylib", "libcublas.12.dylib", "libcurand.10.dylib",
                     "libcufft.11.dylib", "libnvrtc.12.dylib", "libcuda.1.dylib"]:
            assert archive.read("torch/lib/" + name) == (toolkit / name).read_bytes() == (install / name).read_bytes(), name
assert (install / "libtinycudnn.dylib").read_bytes() == (
    work / "libtinycudnn.dylib"
).read_bytes()
data = {
    "wheel": wheel.name,
    "cudart_sha256": hashlib.sha256(
        (install / "libcudart.12.dylib").read_bytes()
    ).hexdigest(),
    "dylib_sha256": hashlib.sha256(
        (install / "libtinycudnn.dylib").read_bytes()
    ).hexdigest(),
    "implementation": "TinyDNN 0.6.0",
    "torch.backends.cudnn.is_available": True,
    "torch.backends.cudnn.version": 600,
    "sha256": digest,
    "fallback": "Fallback checks passed",
    "extended": extensions,
    "api": next(s for s in lines if s.startswith("Native API passed")),
    "operators": ops,
    "cifar10_cudnn_enabled": cifar,
    "regression": passed + ["FFT sweep: 40 passed, 0 failed"],
}
out = work / "tinycudnn28.json"
out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
print(out, digest)
