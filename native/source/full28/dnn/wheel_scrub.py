"""Remove build-machine paths from a finished wheel and rewrite RECORD (P3.1).

usage: wheel_scrub.py WHEEL NATIVE_DIR [ALIAS_DIR=LOGICAL_DIR ...]

setup.py bdist_wheel links the Python extensions and copies headers, CMake
configs and generated .pyc files after the library scrub in clean_package.sh,
so the finished wheel is checked member by member:
  - __pycache__/*.pyc are dropped (upstream wheels do not ship them; their
    co_filename is the build tree);
  - Mach-O members lose /Users and /Volumes LC_RPATHs, the native directory is
    rewritten in place at the same length, the debug map is stripped and the
    file is re-signed;
  - text members get the native directory replaced by /localllm/native.
Any member still naming /Users/ or /Volumes/ fails the run; the wheel is only
replaced when every member is clean.
"""
import base64, hashlib, os, re, subprocess, sys, tempfile, zipfile

wheel, native = sys.argv[1], sys.argv[2]
aliases = [a.split("=", 1) for a in sys.argv[3:]]
NEW = "/localllm/native"
BAD = re.compile(rb"/Users/|/Volumes/")
llvm_int = os.path.join(native, "build/cache/toolchain/clang21/bin/llvm-install-name-tool")


def logical(data: bytes) -> bytes:
    for alias, real in aliases:  # e.g. the firmlinked build volume -> the symlinked path under native
        data = data.replace(alias.encode(), real.encode())
    return data


def fix_text(data: bytes) -> bytes:
    return logical(data).replace(native.encode(), NEW.encode())


def fix_macho(name: str, data: bytes) -> bytes:
    nat = native.encode()
    pad = NEW.encode() + b"/" * (len(nat) - len(NEW))
    data = data.replace(nat, pad)
    with tempfile.TemporaryDirectory() as t:
        f = os.path.join(t, os.path.basename(name))
        open(f, "wb").write(data)
        out = subprocess.run(["otool", "-l", f], capture_output=True, text=True, check=True).stdout
        rp = [m for m in re.findall(r"^\s+path (.*) \(offset \d+\)$", out, re.M) if m.startswith(("/Users", "/Volumes"))]
        if rp:
            args = [x for p in rp for x in ("-delete_rpath", p)]
            tool = llvm_int if len(data) > 200_000_000 else "install_name_tool"
            subprocess.run([tool, *args, f], check=True)
        if BAD.search(open(f, "rb").read()):
            subprocess.run(["strip", "-S", f], check=True, capture_output=True)
        subprocess.run(["codesign", "--force", "-s", "-", f], check=True, capture_output=True)
        return open(f, "rb").read()


def is_macho(data: bytes) -> bool:
    return data[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")


src = zipfile.ZipFile(wheel)
record = next(i.filename for i in src.infolist() if i.filename.endswith(".dist-info/RECORD"))
tmp = wheel + ".scrub"
rows, left, dropped, fixed = [], [], 0, 0
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
    for info in src.infolist():
        n = info.filename
        if n == record:
            continue
        if "/__pycache__/" in n and n.endswith(".pyc"):
            dropped += 1
            continue
        data = src.read(info)
        if BAD.search(data):
            data = fix_macho(n, data) if is_macho(data) else fix_text(data)
            fixed += 1
            if BAD.search(data):
                left.append(n)
        zi = zipfile.ZipInfo(n, info.date_time)
        zi.external_attr, zi.compress_type = info.external_attr, zipfile.ZIP_DEFLATED
        dst.writestr(zi, data)
        h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{n},sha256={h},{len(data)}")
    rows.append(f"{record},,")
    zr = zipfile.ZipInfo(record, src.getinfo(record).date_time)
    zr.external_attr, zr.compress_type = src.getinfo(record).external_attr, zipfile.ZIP_DEFLATED
    dst.writestr(zr, "\n".join(rows) + "\n")
if left:
    os.unlink(tmp)
    sys.exit("build-machine path left in wheel members:\n  " + "\n  ".join(left))
os.replace(tmp, wheel)
print(f"wheel scrub: {fixed} members fixed, {dropped} pyc dropped, 0 members with /Users or /Volumes")
