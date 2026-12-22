"""Assemble PTX files into cubins (default sm_86) with NVIDIA ptxas in the compiler VM.

Usage: ptxas.py OUT_DIR a.ptx [b.ptx ...]
Each input NAME.ptx produces OUT_DIR/NAME.cubin. Inputs are batched so one
guest boot handles many files; a batch is bounded by guest RAM.
"""

import argparse
import fcntl
import os
import re
import stat
import subprocess
import tarfile
import tempfile
from pathlib import Path

from image import BUILD, HERE, Archive

# The guest root filesystem, ptxas and inputs share 1.5 GiB of RAM.
BATCH_BYTES = 256 << 20


def is_cubin(data, sm):
    # CUDA 12/13 ELF: machine 190, real SM in e_flags bits 15:8.
    return (
        len(data) >= 64
        and data[:6] == b"\x7fELF\x02\x01"
        and int.from_bytes(data[18:20], "little") == 190
        and data[49] == sm
    )


def guest_memory_mb(sources):
    # ptxas on Sort.cu's 22 MB of PTX was killed at 1.5 GiB and passed at
    # 5 GiB; the guest also holds a ~0.4 GiB RAM disk. Scale with the input.
    mb = sum(s.stat().st_size for s in sources) >> 20
    return min(6144, max(1536, 1024 + 200 * mb))


def run_batch(sources, out_dir, timeout, arch):
    # Two guest slots shared by parallel compile jobs: small inputs take one
    # slot, a guest above 3 GiB takes both, which bounds host RAM given to VMs.
    # Set PTXAS_PARALLEL=1 to skip the locks.
    mem = guest_memory_mb(sources)
    env = dict(os.environ, COMPILER_VM_MEMORY_MB=str(mem))
    slots = [open(BUILD / f"ptxas.slot{i}.lock", "w") for i in range(2)]
    try:
        if os.environ.get("PTXAS_PARALLEL") != "1":
            if mem > 3072:
                for f in slots:
                    fcntl.flock(f, fcntl.LOCK_EX)
            else:
                while True:
                    for f in slots:
                        try:
                            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            continue
                    else:
                        fcntl.flock(slots[0], fcntl.LOCK_EX)  # wait, then hold slot 0
                    break
        return _run_batch(sources, out_dir, timeout, arch, env)
    finally:
        for f in slots:
            f.close()


def _run_batch(sources, out_dir, timeout, arch, env):
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        temp = Path(tmp)
        initrd, disk, log = temp / "initrd", temp / "out.img", temp / "console.log"
        subprocess.run(["cp", "-c", BUILD / "base.cpio", initrd], check=True)
        with initrd.open("ab") as stream:
            extra = Archive(stream)
            extra.emit("init", stat.S_IFREG | 0o755, (HERE / "init-ptxas").read_bytes())
            extra.emit("ptx.arch", stat.S_IFREG | 0o644, arch.encode())
            for src in sources:
                extra.emit(f"ptx/{src.stem}.ptx", stat.S_IFREG | 0o644, src.read_bytes())
            extra.finish()
        # Cubins are usually smaller than their PTX; leave generous headroom.
        size = max(32 << 20, 2 * sum(s.stat().st_size for s in sources) + (16 << 20))
        size = (size + (1 << 20) - 1) & ~((1 << 20) - 1)  # VZ disk images: whole sectors
        with disk.open("wb") as stream:
            stream.truncate(size)
        try:
            subprocess.run(
                [BUILD / "compiler-vm", BUILD / "vmlinuz", initrd, disk, log],
                check=True,
                timeout=timeout,
                env=env,
            )
        except Exception:
            if log.exists():
                print(log.read_text(errors="replace")[-4000:])
            raise
        failed = []
        with tarfile.open(disk, "r:") as output:
            files = {e.name.removeprefix("./"): e for e in output if e.isfile()}
            for src in sources:
                entry = files.get(f"{src.stem}.cubin")
                data = output.extractfile(entry).read() if entry else b""
                if not is_cubin(data, int(arch.removeprefix("sm_"))):
                    err = files.get(f"{src.stem}.err")
                    msg = output.extractfile(err).read().decode(errors="replace") if err else ""
                    failed.append((src.name, msg[-2000:]))
                    continue
                target = out_dir / f"{src.stem}.cubin"
                staged = target.with_suffix(".cubin.tmp")
                staged.write_bytes(data)
                staged.replace(target)
            if failed and "compiler.log" in files:
                print(output.extractfile(files["compiler.log"]).read().decode(errors="replace")[-4000:])
        return failed


def assemble(sources, out_dir, timeout=900, arch="sm_86"):
    if not re.fullmatch(r"sm_[0-9]{2,3}", arch):
        raise ValueError(f"Unexpected GPU architecture {arch}")
    out_dir.mkdir(parents=True, exist_ok=True)
    batches, current, used = [], [], 0
    for src in sources:
        if src.suffix != ".ptx" or not src.is_file():
            raise ValueError(f"Expected a .ptx file: {src}")
        n = src.stat().st_size
        if current and used + n > BATCH_BYTES:
            batches.append(current)
            current, used = [], 0
        current.append(src)
        used += n
    if current:
        batches.append(current)
    names = [s.stem for s in sources]
    if len(set(names)) != len(names):
        raise ValueError("PTX basenames must be unique")
    failed = []
    for batch in batches:
        failed += run_batch(batch, out_dir, timeout, arch)
    for name, msg in failed:
        print(f"FAIL {name}\n{msg}")
    if failed:
        raise SystemExit(1)
    print(f"PASS {len(sources)} cubins in {len(batches)} guest boot(s)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arch", default="sm_86")
    cli.add_argument("out_dir", type=Path)
    cli.add_argument("sources", type=Path, nargs="+")
    args = cli.parse_args()
    assemble([s.resolve() for s in args.sources], args.out_dir.resolve(), arch=args.arch)
