"""Recompile selected translation units in scratch, then link isolated CPU and CUDA dylibs."""

import concurrent.futures
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2] / "build/cache/torch28-full"
work = root / "dnn"
src = root / "src"
build = src / "build"
lib = next((work / "stage").glob("torch-*/torch/lib"))
commands = subprocess.check_output(
    [root / "venv/bin/ninja", "-t", "commands", "lib/libtorch_cuda.dylib"],
    cwd=build,
    text=True,
).splitlines()
native = src / "aten/src/ATen/native"
sys.path.insert(0, str(here))
from patches import native_sources  # noqa: E402

edits = native_sources(native)
special = {
    "cudnn/" + n + ".cpp"
    for n in ("RNN", "LossCTC", "AffineGridGenerator", "GridSampler")
}
upstream = work / "upstream"
special.add("../cuda/detail/CUDAHooks.cpp")
assert (upstream / "ATen/cuda/CUDAConfig.h").exists(), "Run probe_upstream.py first"


def run(argv):
    subprocess.run(argv, cwd=build, check=True)


def compile_one(file):
    path = work / file.replace("/", "_")
    obj = path.with_suffix(".o")
    original = next(
        line
        for line in commands
        if line.endswith(
            "/aten/src/ATen/"
            + (file[3:] if file.startswith("../") else "native/" + file)
        )
    )
    args = shlex.split(original)
    old = args[args.index("-o") + 1]
    if not path.exists() or path.read_text() != edits[file]:
        path.write_text(edits[file])
    if not obj.exists() or obj.stat().st_mtime < max(
        path.stat().st_mtime,
        (here / "conv_extra.h").stat().st_mtime
        if file.endswith("ConvPlaceholders.cpp")
        else 0,
        (here / ("stacked.h" if file == "RNN.cpp" else "bridge.h")).stat().st_mtime,
    ):
        print("Compiling", file, flush=True)
        args = args[: args.index("-MD")]
        run(
            args[:1]
            + (["-I" + str(upstream), "-DUSE_CUDNN"] if file in special else [])
            + args[1:]
            + [
                "-Wno-deprecated-declarations",
                "-I" + str(here),
                "-I" + str(work / "include"),
                "-fno-color-diagnostics",
                "-iquote",
                str((native / file).parent),
                "-c",
                str(path),
                "-o",
                str(obj),
            ]
        )
    return old, str(obj)


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    objects = dict(pool.map(compile_one, edits))
dropout = "caffe2/CMakeFiles/torch_cuda.dir/__/aten/src/ATen/native/cuda/Dropout.cu.o"
objects[dropout] = str(work / "Dropout.cu.o")
shutil.copy2(work / "libtinycudnn.dylib", lib)
for kind in ("cpu", "cuda"):
    target = "libtorch_" + kind + ".dylib"
    args = shlex.split(next(s for s in commands if f" -o lib/{target} " in s))[2:-2]
    assert args[args.index("-o") + 1] == "lib/" + target
    relevant = {key: v for key, v in objects.items() if key in args}
    assert len(relevant) == (5 if kind == "cpu" else 8), list(relevant)
    if kind == "cuda":
        args.extend(
            str(upstream / (n + ".o")) for n in ("Descriptors", "Handle", "Types")
        )
        args.append(str(lib / "libtinycudnn.dylib"))
    args = [relevant.get(v, v) for v in args if not v.startswith("-Wl,-rpath,")]
    args[args.index("-o") + 1] = str(work / target)
    args.append("-Wl,-rpath,@loader_path")
    print("Linking", target, flush=True)
    run(args)
    run(["codesign", "-f", "-s", "-", str(work / target)])
    os.replace(work / target, lib / target)
