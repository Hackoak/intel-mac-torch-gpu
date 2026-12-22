"""Fetch checksummed compiler inputs for an offline, diskless x86-64 Linux guest."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "build" / "cuda" / "downloads"


def download(item):
    filename, (url, digest) = item
    path = DEST / filename
    temp = path.with_suffix(path.suffix + ".part")
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    for attempt in range(4):
        source = url
        if attempt >= 2 and filename.endswith(".deb"):
            source = source.replace("deb.debian.org/debian", "ftp.debian.org/debian")
        command = [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "20",
            "--max-time",
            "150",
            "--output",
            str(temp),
        ]
        if temp.exists():
            command.extend(["--continue-at", "-"])
        code = subprocess.run([*command, source]).returncode
        if temp.exists() and hashlib.sha256(temp.read_bytes()).hexdigest() == digest:
            temp.replace(path)
            print("Verified", filename, flush=True)
            return
        if code in (0, 33) or attempt == 2:
            temp.unlink(missing_ok=True)
    raise RuntimeError(f"Unable to verify {url}")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(download, json.loads((HERE / "sources.json").read_text()).items())
        )
