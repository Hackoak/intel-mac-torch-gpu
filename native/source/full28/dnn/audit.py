"""Inventory literal API references, without implying all are required at link time."""

import json
import re
import subprocess
from pathlib import Path

base = Path(__file__).resolve().parents[3] / "build/cache/torch28-full"
aten = base / "src/aten/src/ATen"
dnn = base / "dnn"
(lib,) = (dnn / "venv/lib").glob("python*/site-packages/torch/lib/libtinycudnn.dylib")
names = subprocess.check_output(["nm", "-gU", lib], text=True)
exports = set(re.findall(r"\b_(cudnn\w+)$", names, re.M))
assert {
    "cudnnCreate",
    "cudnnConvolutionForward",
    "cudnnSpatialTfSamplerBackward",
} <= exports


def source(path):
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)


declared = set()
for header in (dnn / "include").glob("*.h"):
    declared.update(re.findall(r"\b(cudnn[A-Z]\w+)\s*\(", source(header)))
uses = {}
for directory in ["native/cudnn", "cudnn"]:
    for path in (aten / directory).iterdir():
        if path.suffix in (".h", ".cpp"):
            refs = set(re.findall(r"\bcudnn[A-Z]\w+", source(path))) & declared
            for name in refs:
                uses.setdefault(name, []).append(str(path.relative_to(aten)))
missing = sorted(uses.keys() - exports)
record = {
    "scope": "Literal references in ATen/{native/cudnn,cudnn} matched against cuDNN 9.10.2 declarations. Includes conditional branches. Excludes generated names and frontend dependencies. Not a linker manifest.",
    "exports": sorted(exports),
    "referenced_and_exported": sorted(uses.keys() & exports),
    "referenced_without_export": {name: sorted(uses[name]) for name in missing},
}
print(json.dumps(record, indent=2))
