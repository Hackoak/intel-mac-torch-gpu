"""Check the installed clean build, its actual runtime imports and quantized dispatch."""

import ctypes
import hashlib
import importlib.metadata
import json
import re
import subprocess
from pathlib import Path

import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parents[3]
d = root / "build/cache/torch28-full/dnn/clean"
package = Path(torch.__file__).resolve().parent
assert package.is_relative_to((d / "venv").resolve())
assert torch.__version__ == importlib.metadata.version("torch") == "2.8.0a0+gitba56102"
assert torch.version.git_version == "ba56102387ef21a3b04b357e5b183d48f0afefc7"
assert "USE_CUDNN=ON" in torch.__config__.show()
assert "USE_CUDNN:BOOL=ON" in (d / "build/CMakeCache.txt").read_text().splitlines()
assert (
    "#define AT_CUDNN_ENABLED() 1"
    in (package / "include/ATen/cuda/CUDAConfig.h").read_text().splitlines()
)
assert (
    torch.backends.cudnn.is_available() and torch._C._cudnn.implementation == "TinyDNN"
)
library = package / "lib/libtinycudnn.dylib"
api = ctypes.CDLL(str(library))
imports = {}
names = set()
for path in sorted((package / "lib").glob("*.dylib")):
    symbols = sorted(
        set(
            re.findall(
                r"^_(cudnn\w+)$",
                subprocess.check_output(["nm", "-u", path], text=True),
                re.M,
            )
        )
    )
    if symbols:
        imports[path.name] = symbols
        names.update(symbols)
# 75 since P2.7 D-1: eager dropout no longer imports cudnnDropoutForward (TinyDNN still implements it; verify_api).
assert len(imports["libtorch_cuda.dylib"]) >= 75
for name in names:
    assert getattr(api, name), name

torch.manual_seed(122)
torch.set_num_threads(2)
checked = 0
for shape in [(3, 7, 8), (2, 5, 7, 8)]:
    q = torch.quantize_per_tensor(torch.randn(shape), 0.02, 0, torch.qint8)
    for ceil in [False, True]:
        cpu = F.max_pool2d(q.dequantize(), 3, 2, 1, ceil_mode=ceil)
        with torch.autograd.profiler.profile(use_kineto=False) as trace:
            out = F.max_pool2d(q.cuda(), 3, 2, 1, ceil_mode=ceil)
        assert out.is_cuda and "aten::quantized_max_pool2d" in {
            e.name for e in trace.function_events
        }
        torch.testing.assert_close(out.cpu().dequantize(), cpu)
        checked += 1
report = {
    "torch": torch.__version__,
    "base": torch.version.git_version,
    "USE_CUDNN": True,
    "AT_CUDNN_ENABLED": True,
    "implementation": torch._C._cudnn.implementation,
    "runtime_version": torch.backends.cudnn.version(),
    "header_version": torch._C._cudnn.header_version,
    "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    "imports": imports,
    "resolved": len(names),
    "quantized_pooling_cases": checked,
}
(d / "clean-imports.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    len(names),
    "unique imports resolved,",
    checked,
    "native quantized max-pooling cases passed",
)
