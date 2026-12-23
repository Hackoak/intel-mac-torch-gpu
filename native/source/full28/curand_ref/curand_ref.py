"""Collect NVIDIA cuRAND reference outputs in the compiler VM (P2.7 27-G).

Usage: curand_ref.py LIBCURAND_SO OUT_DIR DEB_DIR

Boots the compiler guest (native/cuda) once with ref.c and NVIDIA's
libcurand.so in the initramfs, builds ref.c with the guest's gcc, runs it, and
unpacks /out into OUT_DIR. The guest has no GPU: curandCreateGeneratorHost
computes the sequences on the CPU.
"""

import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUDA = HERE.parents[2] / "cuda"
sys.path.insert(0, str(CUDA))
from fetch import DEST  # noqa: E402
from image import BUILD, Archive  # noqa: E402

import io  # noqa: E402

# The guest image has gcc but no assembler or linker (nvcc's host pass only
# preprocesses there). Add Debian bookworm binutils, and the static archives the
# image builder leaves out (gcc links libgcc.a; glibc's libc.so script needs
# libc_nonshared.a).
BINUTILS = [
    "binutils_2.40-2_amd64.deb",
    "binutils-x86-64-linux-gnu_2.40-2_amd64.deb",
    "libbinutils_2.40-2_amd64.deb",
    "libctf0_2.40-2_amd64.deb",
    "libctf-nobfd0_2.40-2_amd64.deb",
    "binutils-common_2.40-2_amd64.deb",
    "zlib1g_1.2.13.dfsg-1_amd64.deb",
    "libjansson4_2.14-2_amd64.deb",
]


def add_deb(archive, path, only_static=False):
    data = subprocess.check_output(["tar", "-xOf", path, "data.tar.xz"])
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|xz") as package:
        for t in package:
            name = t.name.removeprefix("./")
            if not (t.isfile() or t.issym()) or name.startswith("usr/share/"):
                continue
            if only_static and not name.endswith(".a"):
                continue
            if t.issym():
                archive.emit(name, stat.S_IFLNK | 0o777, t.linkname.encode())
            else:
                archive.emit(name, stat.S_IFREG | (t.mode & 0o777), package.extractfile(t).read())

INIT = r"""#!/bin/busybox sh
export PATH=/bin:/usr/bin
/bin/busybox --install -s /bin
exec >/boot.log 2>&1
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
exec </dev/null
for module in virtio virtio_ring virtio_pci_legacy_dev virtio_pci_modern_dev virtio_pci virtio_blk; do
    if [ -r "/modules/$module.ko" ]; then insmod "/modules/$module.ko"; fi
done
mkdir -p /out
i=0
while [ ! -b /dev/vda ] && [ "$i" -lt 100 ]; do sleep 0.05; i=$((i+1)); done
(
    set -x
    gcc -O1 -o /ref /ref.c /curand/libcurand.so.10 -Wl,-rpath,/curand && /ref && echo PASS > /out/success
) >/out/run.log 2>&1
cp /boot.log /out/boot.log
cd /out
tar cf /dev/vda .
sync
poweroff -f
"""


def main(lib, out_dir, debs):
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        temp = Path(tmp)
        initrd, disk, log = temp / "initrd", temp / "out.img", temp / "console.log"
        subprocess.run(["cp", "-c", BUILD / "base.cpio", initrd], check=True)
        with initrd.open("ab") as stream:
            extra = Archive(stream)
            extra.emit("init", stat.S_IFREG | 0o755, INIT.encode())
            extra.emit("ref.c", stat.S_IFREG | 0o644, (HERE / "ref.c").read_bytes())
            extra.emit("curand/libcurand.so.10", stat.S_IFREG | 0o755, lib.read_bytes())
            for name in BINUTILS:
                add_deb(extra, debs / name)
            for name in ("libc6-dev.deb", "libgcc-12-dev.deb"):
                add_deb(extra, DEST / name, only_static=True)
            extra.finish()
        with disk.open("wb") as stream:
            stream.truncate(256 << 20)
        env = {"COMPILER_VM_MEMORY_MB": "3072"}
        import os

        env = dict(os.environ, **env)
        subprocess.run([BUILD / "compiler-vm", BUILD / "vmlinuz", initrd, disk, log], check=True, timeout=1800,
                       env=env)
        with tarfile.open(disk, "r:") as output:
            output.extractall(out_dir, filter="data")
    ok = (out_dir / "success").exists()
    print((out_dir / "run.log").read_text()[-2000:])
    print("PASS" if ok else "FAIL", out_dir)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
