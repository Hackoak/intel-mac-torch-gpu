"""Resolve every imported cuDNN name using the experimental wheel's installed dylib."""

import ctypes
import hashlib
import json
from pathlib import Path

import torch

work = Path(__file__).resolve().parents[3] / "build/cache/torch28-full/dnn"
records = json.loads((work / "upstream/probe.json").read_text())
assert len(records) == 14 and all(r.get("missing") == [] for r in records.values())
names = {name for record in records.values() for name in record["required"]}
path = Path(torch.__file__).parent / "lib/libtinycudnn.dylib"
dylib = ctypes.CDLL(str(path))
assert path.read_bytes() == (work / "libtinycudnn.dylib").read_bytes()
for name in sorted(names):
    assert getattr(dylib, name), name
result = {
    "scope": "Mach-O cuDNN imports in 14 separately compiled PyTorch 2.8 objects. Resolved by name against the installed experimental library. No global vendor backend was enabled.",
    "dylib_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "resolved": len(names),
    "objects": records,
}
(work / "tinycudnn28-upstream.json").write_text(json.dumps(result, indent=2) + "\n")
print(f"{len(names)} distinct cuDNN imports resolved across {len(records)} objects")
