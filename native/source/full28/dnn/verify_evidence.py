"""Bind supplemental results to the installed libraries and the preserved wheel."""

import hashlib
import json
import zipfile
from pathlib import Path

clean = Path(__file__).resolve().parents[3] / "build/cache/torch28-full/dnn/clean"


def digest(stream):
    with stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(name):
    return json.loads((clean / name).read_text())


wheel = read("tinycudnn28.json")
abi = read("abi-inventory.json")
attention = read("full-attention.json")
archive = clean / "dist" / wheel["wheel"]
assert digest(archive.open("rb")) == abi["wheel_sha256"] == wheel["sha256"]
(lib,) = (clean / "venv/lib").glob("python*/site-packages/torch/lib")
with zipfile.ZipFile(archive) as z:
    for name, expected in [
        ("libtorch_cuda", attention["torch_cuda_sha256"]),
        ("libtinycudnn", abi["library_sha256"]),
        ("libcudart.12", wheel["cudart_sha256"]),
    ]:
        filename = name + ".dylib"
        assert digest((lib / filename).open("rb")) == expected, name
        assert digest(z.open("torch/lib/" + filename)) == expected, name
assert len(attention["cases"]) == 4
assert "stale replay rejection passed" in (clean / "update.log").read_text()
attention.update(wheel=wheel["wheel"], wheel_sha256=wheel["sha256"])
(clean / "full-attention.json").write_text(json.dumps(attention, indent=2) + "\n")
print("Wheel and installed CUDA, runtime and TinyDNN libraries match")
