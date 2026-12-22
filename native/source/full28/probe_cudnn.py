"""P2.6: read-only cuDNN and ATen convolution diagnostics for the native wheel."""

import json
import platform
import subprocess
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

WORK = Path(__file__).resolve().parents[2] / "build/cache/torch28-full"
SRC = WORK / "src"
TORCH = Path(torch.__file__).parent
CUDNN = torch.backends.cudnn


def build_info():
    cache = (SRC / "build/CMakeCache.txt").read_text().splitlines()

    def value(name):
        return next(x.split("=", 1)[1] for x in cache if x.startswith(name + ":"))

    cmake = WORK / "venv/bin/cmake"
    header = (TORCH / "include/ATen/cuda/CUDAConfig.h").read_text()
    lib = TORCH / "lib"
    dylibs = sorted(lib.glob("*.dylib"))
    assert dylibs
    deps = subprocess.check_output(["otool", "-L", *dylibs], text=True)
    result = {
        "cache": value("USE_CUDNN"),
        "macro": next(
            x for x in header.splitlines() if x.startswith("#define AT_CUDNN_ENABLED")
        ),
        "frontend": (
            SRC / "third_party/cudnn_frontend/include/cudnn_frontend.h"
        ).exists(),
        "dylibs_checked": len(dylibs),
        "dependencies": [
            x.strip() for x in deps.splitlines() if "libcudnn" in x.lower()
        ],
    }
    # Use the exact upstream discovery module without reconfiguring the wheel.
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        (d / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.18)
project(CheckCudnn NONE)
include(FindPackageHandleStandardArgs)
list(PREPEND CMAKE_MODULE_PATH "${MODULES}")
find_package(CUDNN MODULE)
file(WRITE "${CMAKE_BINARY_DIR}/result.txt" "${CUDNN_FOUND}\n${CUDNN_INCLUDE_PATH}\n${CUDNN_LIBRARY_PATH}\n")
""")
        for static in ("OFF", "ON"):
            folder = d / static
            subprocess.run(
                [
                    cmake,
                    "-S",
                    d,
                    "-B",
                    folder,
                    f"-DMODULES={SRC}/cmake/Modules_CUDA_fix",
                    f"-DCUDA_TOOLKIT_ROOT_DIR={value('CUDA_TOOLKIT_ROOT_DIR')}",
                    f"-DCUDNN_STATIC={static}",
                ],
                stdout=subprocess.DEVNULL,
                check=True,
            )
            found, include, library = (folder / "result.txt").read_text().splitlines()
            result["static" if static == "ON" else "dynamic"] = {
                "found": found,
                "include": include,
                "library": library,
            }
    return result


def direct():
    x = torch.ones(1, 3, 8, 8, device="cuda")
    w = torch.ones(4, 3, 3, 3, device="cuda")
    try:
        y = torch.ops.aten.cudnn_convolution.default(
            x, w, [1, 1], [1, 1], [1, 1], 1, False, False, False
        )
        torch.cuda.synchronize()
    except RuntimeError as ex:
        if "ATen not compiled with cuDNN support" not in str(ex):
            raise
        return str(ex).splitlines()[0]
    torch.testing.assert_close(y.cpu(), F.conv2d(x.cpu(), w.cpu(), padding=1))
    return "passed"


def case(cin, cout, side, k, stride, groups, dtype):
    padding = k // 2 if k == 3 else 0
    x = torch.randn(2, cin, side, side)
    weight = torch.randn(cout, cin // groups, k, k) / (cin * k * k / groups) ** 0.5
    bias = torch.randn(cout) * 0.1
    args = [v.to(dtype).float().requires_grad_() for v in (x, weight, bias)]

    def conv(inputs):
        return F.conv2d(*inputs, stride=stride, padding=padding, groups=groups)

    y = conv(args)
    grad = torch.randn_like(y).to(dtype).float()
    ref = [y.detach(), *torch.autograd.grad(y, args, grad)]
    runs = []
    previous = None
    for enabled in [False, True]:
        inputs = [v.detach().to("cuda", dtype).requires_grad_() for v in args]
        with CUDNN.flags(enabled=enabled, benchmark=False, allow_tf32=False):
            assert CUDNN.enabled == enabled
            backend = torch._C._select_conv_backend(
                *inputs, [stride] * 2, [padding] * 2, [1, 1], False, [0, 0], groups
            )
            with torch.autograd.profiler.profile(use_kineto=False) as prof:
                result = conv(inputs)
                grads = torch.autograd.grad(result, inputs, grad.to("cuda", dtype))
                torch.cuda.synchronize()
            ops = sorted(
                {
                    evt.name
                    for evt in prof.function_events
                    if evt.name.startswith("aten::") and "conv" in evt.name.lower()
                }
            )
        assert all(t.is_cuda and t.dtype == dtype for t in (result, *grads))
        actual = [v.detach().float().cpu() for v in (result, *grads)]
        errors = [
            float((a - b).norm() / b.norm().clamp_min(1e-10))
            for a, b in zip(actual, ref)
        ]
        limit = {torch.float32: 1e-4, torch.float16: 0.01, torch.bfloat16: 0.05}[dtype]
        assert max(errors) < limit and all(torch.isfinite(t).all() for t in actual), (
            errors
        )
        if not CUDNN.is_available():
            assert "cudnn" not in str(backend).lower() and not any(
                "cudnn" in op.lower() for op in ops
            )
            if previous is not None:
                assert all(torch.equal(a, b) for a, b in zip(actual, previous))
        previous = actual
        runs.append(
            {
                "enabled": enabled,
                "backend": str(backend),
                "ops": ops,
                "relative_l2": errors,
            }
        )
    return {
        "shape": [cin, cout, side, k, stride, groups],
        "dtype": str(dtype),
        "runs": runs,
    }


def main():
    assert torch.cuda.is_available() and torch.__version__.startswith("2.8.")
    torch.set_num_threads(2)
    torch.manual_seed(286)
    initial = CUDNN.enabled
    report = {
        "macOS": platform.mac_ver()[0],
        "machine": platform.machine(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "cudnn_available": CUDNN.is_available(),
        "enabled_by_default": initial,
        "version": CUDNN.version(),
        "build": build_info(),
        "direct": direct(),
        "cases": [],
    }
    for shape in [
        (3, 24, 33, 2, 1, 1),
        (24, 64, 32, 3, 1, 1),
        (64, 192, 16, 3, 1, 1),
        (192, 256, 8, 3, 1, 1),
        (16, 32, 32, 3, 2, 1),
        (16, 16, 32, 3, 1, 16),
    ]:
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            report["cases"].append(case(*shape, dtype))
    assert CUDNN.enabled == initial
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
