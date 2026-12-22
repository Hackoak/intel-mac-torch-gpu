"""Fetch the University of Toronto CIFAR-10 binary release via verified ranges."""

import concurrent.futures as cf
import hashlib
import subprocess
from pathlib import Path

URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
SIZE = 170052171
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
PATH = Path(__file__).resolve().parents[1] / "images/data/cifar.tar.gz"


def get(start):
    end = min(SIZE, start + 2**21)
    p = PATH.with_suffix(f".{start}")
    for i in range(8):
        if p.exists() and p.stat().st_size == end - start:
            return p
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "100",
                "--range",
                f"{start}-{end - 1}",
                "-D",
                "-",
                URL,
                "-o",
                p,
            ],
            check=False,
            stdout=subprocess.PIPE,
        )
        if (
            r.returncode
            or not p.exists()
            or p.stat().st_size != end - start
            or f"content-range: bytes {start}-{end - 1}/{SIZE}".encode()
            not in r.stdout.lower()
        ):
            p.unlink(missing_ok=True)
        else:
            return p
    raise RuntimeError(start)


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError(f"Invalid CIFAR-10 archive {path}")


if __name__ == "__main__":
    PATH.parent.mkdir(parents=True, exist_ok=True)
    if not PATH.exists():
        part = PATH.with_suffix(".gz.part")
        with part.open("ab") as f, cf.ThreadPoolExecutor(12) as pool:
            for p in pool.map(get, range(f.tell(), SIZE, 2**21)):
                f.write(p.read_bytes())
                f.flush()
                p.unlink()
                print(f.tell(), SIZE, flush=True)
        try:
            verify(part)
        except ValueError:
            part.unlink()
            raise
        part.rename(PATH)
    verify(PATH)
    print("verified", MD5)
