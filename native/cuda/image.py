"""Generate an initramfs directly from verified Debian and NVIDIA packages."""

import io
import json
import stat
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from fetch import DEST, HERE

BUILD = DEST.parent


class Archive:
    """Linux newc output. Keep Linux paths in the archive, including case-sensitive headers."""

    def __init__(self, out):
        self.out = out
        self.paths = set()

    def emit(self, name, mode, data=b""):
        if name in self.paths or name == ".":
            return
        parent = str(PurePosixPath(name).parent)
        if parent != ".":
            self.emit(parent, stat.S_IFDIR | 0o755)
        self.paths.add(name)
        name = name.encode() + b"\0"
        values = (
            len(self.paths),
            mode,
            0,
            0,
            1,
            0,
            len(data),
            0,
            0,
            0,
            0,
            len(name),
            0,
        )
        self.out.write(b"070701" + b"".join(b"%08x" % v for v in values) + name)
        self.out.write(b"\0" * (-self.out.tell() % 4))
        self.out.write(data)
        self.out.write(b"\0" * (-self.out.tell() % 4))

    def finish(self):
        self.emit("TRAILER!!!", 0)
        self.out.write(b"\0" * (-self.out.tell() % 512))


def add_package(archive, filename):
    path = DEST / filename
    kernel = filename.startswith("linux-image")
    deb = filename.endswith(".deb")
    source = (
        io.BytesIO(subprocess.check_output(["tar", "-xOf", path, "data.tar.xz"]))
        if deb
        else path.open("rb")
    )
    with source, tarfile.open(fileobj=source, mode="r|xz") as package:
        for t in package:
            name = t.name.removeprefix("./")
            if not t.isfile() and not t.issym():
                continue
            if kernel:
                if name.startswith("boot/vmlinuz-"):
                    (BUILD / "vmlinuz").write_bytes(package.extractfile(t).read())
                    continue
                if not name.endswith(".ko") or not Path(name).name.startswith("virtio"):
                    continue
                name = "modules/" + Path(name).name
            elif deb:
                if name.startswith(
                    (
                        "usr/share/",
                        "usr/lib/debug/",
                        "usr/lib/gcc/x86_64-linux-gnu/12/plugin/",
                    )
                ) or name.endswith(".a"):
                    continue
            else:
                name = "cuda/" + name.split("/", 1)[1]
                if name.endswith(".a") or name in (
                    "cuda/bin/nvlink",
                    "cuda/bin/fatbinary",
                ):
                    continue
            if t.issym():
                archive.emit(name, stat.S_IFLNK | 0o777, t.linkname.encode())
            else:
                archive.emit(
                    name, stat.S_IFREG | (t.mode & 0o777), package.extractfile(t).read()
                )


def build():
    temp = BUILD / "base.tmp"
    with temp.open("wb") as out:
        archive = Archive(out)
        for name in ("bin", "dev", "sys", "proc", "tmp", "out", "run", "root"):
            archive.emit(name, stat.S_IFDIR | 0o755)
        for filename in json.loads((HERE / "sources.json").read_text()):
            add_package(archive, filename)
        for cmd in ("gcc", "g++", "cpp"):
            archive.emit("usr/bin/" + cmd, stat.S_IFLNK | 0o777, (cmd + "-12").encode())
        for required in [
            "bin/busybox",
            "modules/virtio_blk.ko",
            "cuda/bin/nvcc",
            "cuda/bin/ptxas",
            "cuda/nvvm/bin/cicc",
            "lib64/ld-linux-x86-64.so.2",
            "usr/bin/gcc-12",
        ]:
            if required not in archive.paths:
                raise RuntimeError(f"Missing {required}")
        archive.finish()
    temp.replace(BUILD / "base.cpio")
    print(len(archive.paths), "guest paths")


if __name__ == "__main__":
    build()
