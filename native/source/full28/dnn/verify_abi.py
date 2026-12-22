"""List the actual gap between pinned header declarations and clean wheel exports."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[3]
base = root / "build/cache/torch28-full/dnn"
clean = base / "clean"
(lib,) = (clean / "venv/lib").glob("python*/site-packages/torch/lib/libtinycudnn.dylib")
wheel = json.loads((clean / "tinycudnn28.json").read_text())
imports = json.loads((clean / "clean-imports.json").read_text())
digest = hashlib.sha256(lib.read_bytes()).hexdigest()
assert digest == imports["library_sha256"] == wheel["dylib_sha256"]
exports = set(
    re.findall(
        r"\b_(cudnn\w+)$", subprocess.check_output(["nm", "-gU", lib], text=True), re.M
    )
)
required = set().union(*imports["imports"].values())
assert required <= exports
families = {}
declared = set()
for name in [
    "cudnn",
    "cudnn_graph",
    "cudnn_cnn",
    "cudnn_ops",
    "cudnn_adv",
    "cudnn_backend",
]:
    header = base / "include" / (name + ".h")
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", header.read_text(), flags=re.S)
    functions = set(re.findall(r"\bCUDNNWINAPI\s+(cudnn[A-Z]\w*)\s*\(", source))
    assert functions == set(re.findall(r"^(cudnn[A-Z]\w*)\s*\(", source, re.M)), name
    if not functions:
        continue
    declared.update(functions)
    families[name] = {
        "header_sha256": hashlib.sha256(header.read_bytes()).hexdigest(),
        "declared": len(functions),
        "exported": sorted(functions & exports),
        "missing": sorted(functions - exports),
    }
baseline = json.loads(Path(__file__).with_name("abi-build16.json").read_text())
if families.keys() != baseline["families"].keys():
    raise ValueError("Pinned header families changed")
for name, previous in baseline["families"].items():
    current = families[name]
    if previous["header_sha256"] != current["header_sha256"]:
        raise ValueError(f"Pinned header changed {name}")
    lost = set(previous["exported"]) - set(current["exported"])
    if lost:
        raise ValueError(f"Lost build 16 exports {sorted(lost)}")
if required != set(baseline["required"]):
    print("PyTorch imports have changed since build 16")
report = {
    "required": sorted(required),
    "scope": "Symbol names only. Pinned cuDNN 9.10.2 public C headers and the installed TinyDNN Mach-O library. An export does not establish semantic or binary compatibility.",
    "wheel": wheel["wheel"],
    "wheel_sha256": wheel["sha256"],
    "library_sha256": digest,
    "declared": len(declared),
    "exported_declarations": len(declared & exports),
    "missing_declarations": len(declared - exports),
    "required_imports": len(required),
    "imports_outside_headers": sorted(required - declared),
    "exports_outside_headers": sorted(exports - declared),
    "families": families,
}
(clean / "abi-inventory.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    {
        key: value
        for key, value in report.items()
        if key
        not in (
            "scope",
            "required",
            "families",
            "wheel",
            "wheel_sha256",
            "library_sha256",
        )
    }
)
