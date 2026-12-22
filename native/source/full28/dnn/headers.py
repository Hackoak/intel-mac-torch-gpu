"""Fetch only the public cuDNN declarations from a pinned wheel, no vendor libraries."""

import hashlib
import subprocess
import zipfile
from pathlib import Path

URL = "https://files.pythonhosted.org/packages/ba/51/e123d997aa098c61d029f76663dedbfb9bc8dcf8c60cbd6adbe42f76d049/nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl"
out = Path(__file__).resolve().parents[3] / "build/cache/torch28-full/dnn/include"


def fetch(span, digest):
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--max-filesize",
            "80000",
            "--max-time",
            "45",
            "--range",
            span,
            URL,
        ]
    )
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("header archive range checksum mismatch")
    return data


if __name__ == "__main__":
    prefix = fetch(
        "0-70248", "8f8cbef03239d64d7bdb5771c4f55a6bde50b8236f1f752eecf833b82ba9b55a"
    )
    suffix = fetch(
        "-65536", "c5403c3011d3b9d723fe121c840a4ac664fb9a66ded8d1908d5f21817d631797"
    )
    import tempfile

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=out.parent) as f:
        f.write(prefix)
        f.seek(706758467 - len(suffix))
        f.write(suffix)
        with zipfile.ZipFile(f) as z:
            for name in z.namelist():
                if name.startswith("nvidia/cudnn/include/") and name.endswith(".h"):
                    (out / Path(name).name).write_bytes(z.read(name))
