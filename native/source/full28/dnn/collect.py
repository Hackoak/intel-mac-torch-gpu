"""Publish a consistent set of local P2.6 reports to native/results."""

import hashlib
import json
from pathlib import Path

native = Path(__file__).resolve().parents[3]
work = native / "build/cache/torch28-full/dnn"
reports = {
    "tinycudnn28": "tinycudnn28",
    "tinycudnn28-coverage": "tinycudnn28-coverage",
    "tinycudnn28-upstream": "tinycudnn28-upstream",
    "tinycudnn28-tests": "upstream-tests",
}
data = {k: json.loads((work / f"{v}.json").read_text()) for k, v in reports.items()}
local = data["tinycudnn28"]
imports = data["tinycudnn28-upstream"]
tests = data["tinycudnn28-tests"]
assert not data["tinycudnn28-coverage"]["referenced_without_export"]
assert tests["library_sha256"] == imports["dylib_sha256"] == local["dylib_sha256"]
assert tests["backend"] == local["torch.backends.cudnn.version"]
assert tests["torch"] == local["operators"]["torch"]
assert (
    not tests["errors"] and not tests["failures"] and not tests["unexpected_successes"]
)
assert tests["ran"] == len(tests["tests"]) >= 106 and tests["passed"] >= 98
with (work / "dist" / local["wheel"]).open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == local["sha256"]
for key, value in data.items():
    path = native / "results" / f"{key}.json"
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(path)
