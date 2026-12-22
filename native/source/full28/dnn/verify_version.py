"""Verify implementation identity without claiming vendor compatibility."""

import ctypes as ct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_api import BAD, check, lib  # noqa: E402

lib.cudnnGetVersion.restype = ct.c_size_t
lib.cudnnGetCudartVersion.restype = ct.c_size_t
parts = []
for key in range(3):
    value = ct.c_int(-1)
    check("GetProperty", key, ct.byref(value))
    parts.append(value.value)
check("GetProperty", 0, None, expected=BAD)
assert parts == [0, 6, 0]
assert lib.cudnnGetVersion() == 10000 * parts[0] + 100 * parts[1] + parts[2]
assert lib.cudnnGetCudartVersion() == 12080
assert torch.backends.cudnn.is_available() and torch.backends.cudnn.version() == 600
binding = torch._C._cudnn
assert binding.implementation == "TinyDNN" and binding.header_version == 91002
assert binding.getCompileVersion() == binding.getRuntimeVersion() == tuple(parts)
assert "TinyDNN (cuDNN compatibility) 0.6" in torch.__config__.show()
print("TinyDNN 0.6.0 identity and CUDA 12.8 build metadata passed")
