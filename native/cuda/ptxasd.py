"""A long-lived ptxas: one compiler VM serving PTX-to-cubin jobs (P2.7 27-H, limit H-1).

ptxas.py boots a guest for every batch, about 8 s each; runtime compilation (NVRTC, the driver's PTX JIT) asks for one
small cubin at a time, so that boot was nearly all of every compile. This keeps one guest (init-ptxasd) running and
sends it jobs over its console pipe (compiler-vm with COMPILER_VM_SERVE=1): still no network, no host files.

  ptxasd.py compile --arch sm_86 IN.ptx OUT.cubin   client: starts the daemon if none is running, sends one job
  ptxasd.py serve                                   the daemon (started by the client, detached)
  ptxasd.py stop                                    ask a running daemon to power its guest off

The daemon listens on a Unix socket in the tinyjit cache directory, serves one job at a time, and powers the guest off
after PTXASD_IDLE seconds without a job (default 120), because the guest holds its RAM while it runs.
"""

import argparse
import base64
import fcntl
import os
import select
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with -I: the script's own directory is not on the path
from image import BUILD, HERE, Archive  # noqa: E402

STATE = Path(os.environ.get("TINYJIT_CACHE") or Path.home() / "Library/Caches/tinyjit")
if str(STATE) == "0":
    STATE = Path(tempfile.gettempdir()) / "tinyjit-ptxasd"
SOCK = STATE / "ptxasd.sock"
LOCK = STATE / "ptxasd.lock"
LOG = STATE / "ptxasd.log"


def readline(stream, deadline):
    """One line from the guest's pipe, or None at the deadline."""
    buf = bytearray()
    fd = stream.fileno()
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        r, _, _ = select.select([fd], [], [], left)
        if not r:
            return None
        b = os.read(fd, 1)
        if not b:
            return None
        if b == b"\n":
            return bytes(buf)
        buf += b


def serve():
    STATE.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 0  # another daemon owns the socket
    idle = float(os.environ.get("PTXASD_IDLE", "120"))
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        tmp = Path(tmp)
        initrd, disk, console = tmp / "initrd", tmp / "out.img", tmp / "console.log"
        subprocess.run(["cp", "-c", BUILD / "base.cpio", initrd], check=True)
        with initrd.open("ab") as stream:
            a = Archive(stream)
            a.emit("init", stat.S_IFREG | 0o755, (HERE / "init-ptxasd").read_bytes())
            a.finish()
        with disk.open("wb") as d:
            d.truncate(16 << 20)
        env = dict(os.environ, COMPILER_VM_SERVE="1")
        vm = subprocess.Popen([BUILD / "compiler-vm", BUILD / "vmlinuz", initrd, disk, console],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        ready = readline(vm.stdout, time.monotonic() + 120)
        if not ready or not ready.startswith(b"READY"):
            print("ptxasd: the guest did not come up", file=sys.stderr)
            vm.kill()
            return 1
        print(f"ptxasd: guest ready ({ready.decode(errors='replace')}), pid {os.getpid()}", file=sys.stderr, flush=True)
        try:
            SOCK.unlink()
        except FileNotFoundError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(SOCK))
        os.chmod(SOCK, 0o600)
        srv.listen(16)
        last = time.monotonic()
        jobs = 0
        try:
            while True:
                r, _, _ = select.select([srv], [], [], 1.0)
                if vm.poll() is not None:
                    print("ptxasd: the guest stopped", file=sys.stderr)
                    return 1
                if not r:
                    if time.monotonic() - last > idle:
                        break
                    continue
                conn, _ = srv.accept()
                with conn:
                    f = conn.makefile("rwb")
                    header = f.readline().strip()
                    if header == b"STOP":
                        break
                    body = f.readline()
                    parts = header.split()
                    if len(parts) != 2 or parts[0] != b"JOB" or not parts[1].startswith(b"sm_"):
                        f.write(b"DONE 2\n\n" + base64.b64encode(b"ptxasd: bad request") + b"\n")
                        f.flush()
                        continue
                    vm.stdin.write(header + b"\n" + body.rstrip(b"\n") + b"\n")
                    vm.stdin.flush()
                    deadline = time.monotonic() + 900
                    done = readline(vm.stdout, deadline)
                    cubin = readline(vm.stdout, deadline)
                    log = readline(vm.stdout, deadline)
                    if done is None or cubin is None or log is None:
                        print("ptxasd: no answer from the guest", file=sys.stderr)
                        vm.kill()
                        return 1
                    f.write(done + b"\n" + cubin + b"\n" + log + b"\n")
                    f.flush()
                    jobs += 1
                    last = time.monotonic()
        finally:
            srv.close()
            try:
                SOCK.unlink()
            except FileNotFoundError:
                pass
            if vm.poll() is None:
                try:
                    vm.stdin.write(b"QUIT\n")
                    vm.stdin.flush()
                    vm.wait(30)
                except Exception:  # noqa: BLE001
                    vm.kill()
            print(f"ptxasd: stopped after {jobs} jobs", file=sys.stderr, flush=True)
    return 0


def connect(timeout):
    deadline = time.monotonic() + timeout
    started = False
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(str(SOCK))
            return s
        except OSError:
            s.close()
        if not started:
            STATE.mkdir(parents=True, exist_ok=True)
            with open(LOG, "ab") as log:
                subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "serve"], cwd=HERE,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            started = True
        if time.monotonic() > deadline:
            return None
        time.sleep(0.2)


def compile_one(arch, src, dst):
    ptx = Path(src).read_bytes()
    s = connect(180)
    if s is None:
        print("ptxasd: no daemon (see %s)" % LOG, file=sys.stderr)
        return 3
    with s:
        f = s.makefile("rwb")
        f.write(f"JOB {arch}\n".encode() + base64.b64encode(ptx) + b"\n")
        f.flush()
        done, cubin, log = f.readline().strip(), f.readline().strip(), f.readline().strip()
    if not done.startswith(b"DONE"):
        print("ptxasd: the daemon closed the connection", file=sys.stderr)
        return 3
    text = base64.b64decode(log).decode(errors="replace") if log else ""
    if text:
        sys.stderr.write(text)
    status = int(done.split()[1])
    if status == 0:
        Path(dst).write_bytes(base64.b64decode(cubin))
    return status


def stop():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(str(SOCK))
    except OSError:
        return 0
    with s:
        s.sendall(b"STOP\n")
    return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--arch", default="sm_86")
    c.add_argument("src")
    c.add_argument("dst")
    sub.add_parser("serve")
    sub.add_parser("stop")
    a = cli.parse_args()
    if a.cmd == "serve":
        sys.exit(serve())
    if a.cmd == "stop":
        sys.exit(stop())
    sys.exit(compile_one(a.arch, a.src, a.dst))
