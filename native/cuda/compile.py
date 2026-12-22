"""Compile one self-contained CUDA translation unit with NVIDIA nvcc for GA106."""

import argparse
import hashlib
import stat
import subprocess
import tarfile
import tempfile
from pathlib import Path

from image import BUILD, HERE, Archive


def compile_kernel(source, destination):
    if not source.is_file() or source.suffix != ".cu":
        raise ValueError("Expected a .cu source file")
    if destination.suffix != ".cubin":
        raise ValueError("Expected a .cubin output file")
    if not (BUILD / "base.cpio").exists():
        raise RuntimeError("Run native/cuda/setup.sh to install the compiler")
    if not destination.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {destination.parent}")
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        temp = Path(tmp)
        initrd = temp / "initrd"
        disk = temp / "out.img"
        log = temp / "console.log"
        subprocess.run(["cp", "-c", BUILD / "base.cpio", initrd], check=True)
        with initrd.open("ab") as stream:
            extra = Archive(stream)
            extra.emit("init", stat.S_IFREG | 0o755, (HERE / "init").read_bytes())
            extra.emit("input.cu", stat.S_IFREG | 0o644, source.read_bytes())
            extra.finish()
        with disk.open("wb") as stream:
            stream.truncate(32 << 20)
        try:
            subprocess.run(
                [BUILD / "compiler-vm", BUILD / "vmlinuz", initrd, disk, log],
                check=True,
                timeout=90,
            )
        finally:
            if log.exists() and log.stat().st_size:
                print(log.read_text(errors="replace")[:4000])
        with tarfile.open(disk, "r:") as output:
            files = {
                entry.name.removeprefix("./"): entry
                for entry in output
                if entry.isfile()
            }
            if "compiler.log" not in files:
                raise RuntimeError("No compiler output. Check the guest console.")
            print(
                output.extractfile(files["compiler.log"])
                .read()
                .decode(errors="replace"),
                end="",
            )
            if "success" not in files or "device.cubin" not in files:
                raise RuntimeError("CUDA compilation failed")
            cubin = output.extractfile(files["device.cubin"]).read()
        # CUDA 13 ELF OSABI 0x41, ABI v8 stores the real SM in e_flags bits 15:8.
        if not (
            cubin[:6] == b"\x7fELF\x02\x01"
            and int.from_bytes(cubin[18:20], "little") == 190
            and len(cubin) >= 64
            and cubin[7:9] == b"\x41\x08"
            and cubin[49] == 86
        ):
            raise ValueError("Expected a 64-bit NVIDIA sm_86 ELF binary")
        # Never replace an earlier successful build with a partial output.
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            staged = Path(staging) / "device.cubin"
            staged.write_bytes(cubin)
            staged.replace(destination)
        print(
            "CUBIN",
            destination.name,
            len(cubin),
            "bytes",
            hashlib.sha256(cubin).hexdigest(),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("-o", "--output", type=Path, required=True)
    args = cli.parse_args()
    compile_kernel(args.source, args.output)
