"""Build the guarded CUDA dropout path with the original Ninja flags."""

import shlex
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2] / "build/cache/torch28-full"
src = root / "src"
work = root / "dnn"
build = src / "build"
target = "caffe2/CMakeFiles/torch_cuda.dir/__/aten/src/ATen/native/cuda/Dropout.cu.o"
file = work / "Dropout.cu"
obj = work / "Dropout.cu.o"
source = src / "aten/src/ATen/native/cuda/Dropout.cu"
sys.path.insert(0, str(here))
from patches import dropout_source  # noqa: E402

text = dropout_source(source)
file.write_text(text)
args = shlex.split(
    subprocess.check_output(
        [root / "venv/bin/ninja", "-t", "commands", target], cwd=build, text=True
    ).splitlines()[-1]
)
args = args[: args.index("-MD")] + [
    "-DUSE_CUDNN",
    "-I" + str(here),
    "-I" + str(work / "upstream"),
    "-I" + str(work / "include"),
    "-Wno-deprecated-declarations",
    "-x",
    "cuda",
    "-c",
    str(file),
    "-o",
    str(obj),
]
subprocess.run(args, cwd=build, check=True)
