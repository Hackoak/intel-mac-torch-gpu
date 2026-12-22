"""Compile from source and compare every GPU result to a CPU reference."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from compile import BUILD, HERE, compile_kernel

SERVER = Path("/usr/local/bin/tinygpu-fw-server")
PROGRAM = BUILD / "launcher" / "verify_kernel"
SOURCE = HERE / "scaled_relu.cu"


def status():
    data = json.loads(
        subprocess.check_output([SERVER, "status", "card0", "--json"], timeout=10)
    )
    return {
        key: data[key]
        for key in ("chip", "fw", "boots", "resets", "vram_free_mib", "gpu_temp_c")
    }


def verify(negative):
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    with TemporaryDirectory(dir=BUILD) as tmp:
        output = Path(tmp) / "scaled_relu.cubin"
        compile_kernel(SOURCE, output)
        if (
            SOURCE.read_bytes() == b""
            or hashlib.sha256(SOURCE.read_bytes()).hexdigest() != source_hash
        ):
            raise RuntimeError("Kernel source changed during the build")
        linked = subprocess.check_output(["otool", "-L", PROGRAM], text=True)
        libraries = "\n".join(linked.splitlines()[1:]).lower()
        if any(name in libraries for name in ("libggml", "libtorch", "python")):
            raise RuntimeError("Unexpected dependency in native launcher")
        before = status()
        if before["chip"] != "GA106":
            raise RuntimeError("This fixture requires a GA106 card")
        result = json.loads(subprocess.check_output([PROGRAM, output], timeout=60))
        after = status()
        for name in ("boots", "resets"):
            if before[name] != after[name]:
                raise RuntimeError(f"Firmware counter changed: {name}")
        expected = {
            "launches": 14,
            "values_checked": 2106956,
            "guard_values_checked": 3584,
            "max_absolute_error": 0,
        }
        if any(result.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"Unexpected validation results: {result}")
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        output.replace(BUILD / output.name)
        if negative:
            check_failures(Path(tmp))
    report = {
        "source_sha256": source_hash,
        "cubin_sha256": digest,
        "sm": 86,
        "result": result,
        "firmware_before": before,
        "firmware_after": after,
        "negative_tests": "passed" if negative else "skipped",
        "host_libraries": [s.strip().split(" (")[0] for s in linked.splitlines()[1:]],
    }
    print(json.dumps(report, indent=2))
    results = HERE.parent / "results"
    results.mkdir(exist_ok=True)
    (results / "cuda-kernel.json").write_text(json.dumps(report, indent=2) + "\n")


def check_failures(tmp):
    # Rejected inputs never reach tinynv_init_socket.
    binary = tmp / "invalid.cubin"
    invalid = bytearray((BUILD / "scaled_relu.cubin").read_bytes())
    invalid[49] = 89
    binary.write_bytes(invalid)
    reject = subprocess.run(
        [PROGRAM, binary], text=True, capture_output=True, timeout=10
    )
    if reject.returncode == 0 or "Expected a CUDA 13 sm_86 cubin" not in reject.stderr:
        raise RuntimeError("Launcher should reject the wrong architecture")
    bad_source = tmp / "broken.cu"
    bad_source.write_text('extern "C" __global__ void broken( {\n')
    previous = binary.read_bytes()
    failed = subprocess.run(
        [HERE / "compile", bad_source, "-o", binary],
        capture_output=True,
        text=True,
        timeout=105,
    )
    if (
        failed.returncode == 0
        or "/input.cu(" not in failed.stdout
        or binary.read_bytes() != previous
    ):
        raise RuntimeError(
            f"Failure test did not preserve output or print diagnostics: {failed.stdout} {failed.stderr}"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--negative",
        action="store_true",
        help="Also check invalid source and wrong-architecture rejection",
    )
    verify(cli.parse_args().negative)
