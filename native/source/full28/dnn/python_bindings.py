"""Build the actual PyTorch CUDA backend bindings against the local implementation."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2] / "build/cache/torch28-full"
src = root / "src"
build = src / "build"
work = root / "dnn"
(lib,) = (work / "stage").glob("torch-*/torch/lib")
commands = subprocess.check_output(
    [root / "venv/bin/ninja", "-t", "commands", "lib/libtorch_python.dylib"],
    cwd=build,
    text=True,
).splitlines()


def run(args):
    subprocess.run(args, cwd=build, check=True)


sys.path.insert(0, str(here))
from patches import binding_source  # noqa: E402

objects = {}
for name, template in [
    ("Module", "Module"),
    ("cuda/Module", "cuda/Module"),
    ("cuda/shared/cudnn", "cuda/shared/cudart"),
]:
    source = src / "torch/csrc" / (name + ".cpp")
    file = work / ("bindings_" + name.replace("/", "_") + ".cpp")
    obj = file.with_suffix(".o")
    text = source.read_text()
    if name.endswith("/cudnn"):
        text = binding_source(text)
    if not file.exists() or file.read_text() != text:
        file.write_text(text)
    cmd = shlex.split(
        next(s for s in commands if s.endswith("/torch/csrc/" + template + ".cpp"))
    )
    if name == template:
        objects[cmd[cmd.index("-o") + 1]] = str(obj)
    if not obj.exists() or obj.stat().st_mtime < max(
        file.stat().st_mtime, (here / "version.h").stat().st_mtime
    ):
        print("Building", name, flush=True)
        run(
            [
                cmd[0],
                "-DUSE_CUDNN",
                "-I" + str(work / "upstream"),
                "-I" + str(work / "include"),
                "-I" + str(here),
                *cmd[1 : cmd.index("-MD")],
                "-Wno-deprecated-declarations",
                "-iquote",
                str(source.parent),
                "-c",
                str(file),
                "-o",
                str(obj),
            ]
        )
target = "libtorch_python.dylib"
args = shlex.split(next(s for s in commands if f" -o lib/{target} " in s))[2:-2]
assert len(objects) == 2 and set(objects).issubset(args)
args = [objects.get(s, s) for s in args if not s.startswith("-Wl,-rpath,")]
args[args.index("-o") + 1] = str(work / target)
run(args + [str(obj), str(work / "libtinycudnn.dylib"), "-Wl,-rpath,@loader_path"])
run(["codesign", "-f", "-s", "-", str(work / target)])
os.replace(work / target, lib / target)
shutil.copy2(
    work / "upstream/ATen/cuda/CUDAConfig.h",
    lib.parent / "include/ATen/cuda/CUDAConfig.h",
)
