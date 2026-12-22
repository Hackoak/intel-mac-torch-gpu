"""Compile unmodified upstream translation units in scratch and inspect their Mach-O imports."""

import json
import re
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path

base = Path(__file__).resolve().parents[3] / "build/cache/torch28-full"
src = base / "src"
work = base / "dnn"
scratch = work / "upstream"
config = Path("ATen/cuda/CUDAConfig.h")
config_file = scratch / config
config_file.parent.mkdir(parents=True, exist_ok=True)
original = (src / "aten/src" / config).read_text()
assert "#define AT_CUDNN_ENABLED() 0" in original
config_file.write_text(
    original.replace("#define AT_CUDNN_ENABLED() 0", "#define AT_CUDNN_ENABLED() 1")
)
cmds = subprocess.check_output(
    [base / "venv/bin/ninja", "-t", "commands", "lib/libtorch_cuda.dylib"],
    text=True,
    cwd=src / "build",
).splitlines()
exports = set(
    re.findall(
        r"\b_(cudnn\w+)$",
        subprocess.check_output(["nm", "-gU", work / "libtinycudnn.dylib"], text=True),
        re.M,
    )
)
report = {}
for name in [
    "Conv_v8",
    "Conv_v7",
    "RNN",
    "LossCTC",
    "BatchNorm",
    "GridSampler",
    "AffineGridGenerator",
    "MHA",
    "Descriptors",
    "Handle",
    "Types",
    "AutocastRNN",
    "CUDAHooks",
    "PythonBindings",
]:
    suffix = (
        "/cuda/detail/CUDAHooks.cpp"
        if name == "CUDAHooks"
        else "/cudnn/" + name + ".cpp"
    )
    choices = [s for s in cmds if s.endswith(suffix)]
    if choices:
        args = shlex.split(choices[0])
    else:
        # USE_CUDNN=0 excluded these source files from the original build.
        args = shlex.split(next(s for s in cmds if s.endswith("/cudnn/BatchNorm.cpp")))
        source = src / "aten/src/ATen/cudnn" / (name + ".cpp")
        if name == "PythonBindings":
            source = src / "torch/csrc/cuda/shared/cudnn.cpp"
        assert source.exists()
        args[-1] = str(source)
    obj = scratch / (name + ".o")
    args = [
        args[0],
        "-I" + str(scratch),
        "-I" + str(work / "include"),
        "-I" + str(src / "third_party/cudnn_frontend/include"),
        "-DUSE_CUDNN",
        "-I" + sysconfig.get_path("include"),
        "-I" + str(src / "third_party/pybind11/include"),
        "-Wno-deprecated-declarations",
        *args[1 : args.index("-MD")],
        "-fno-color-diagnostics",
        "-c",
        args[-1],
        "-o",
        str(obj),
    ]
    if "--inspect-only" in sys.argv or ("--resume" in sys.argv and obj.exists()):
        if not obj.exists():
            raise FileNotFoundError(obj)
        result = subprocess.CompletedProcess(
            args, 0, stderr=(scratch / (name + ".log")).read_text()
        )
    else:
        obj.unlink(missing_ok=True)
        result = subprocess.run(args, cwd=src / "build", capture_output=True, text=True)
    if (
        result.returncode
        or not (scratch / (name + ".log")).exists()
        or "--inspect-only" not in sys.argv
    ):
        (scratch / (name + ".log")).write_text(result.stderr)
    if result.returncode:
        errors = [
            v.split("error: ")[-1] for v in result.stderr.splitlines() if "error:" in v
        ]
        report[name] = {"errors": errors[:4]}
    else:
        uses = set(
            re.findall(
                r"\b_(cudnn\w+)$",
                subprocess.check_output(["nm", "-u", obj], text=True),
                re.M,
            )
        )
        report[name] = {"required": sorted(uses), "missing": sorted(uses - exports)}
    print(name, report[name].get("errors", report[name].get("missing")), flush=True)
    (scratch / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
