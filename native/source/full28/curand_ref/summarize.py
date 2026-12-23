"""Condense NVIDIA cuRAND reference outputs into curand_reference.json (P2.7 27-G).

Usage: summarize.py REF_OUT_DIR OUT_JSON

REF_OUT_DIR is what curand_ref.py collected from NVIDIA's libcurand 10.3.9.
For every case the local generators reproduce bit for bit (raw 32- and 64-bit
draws, uniform floats and doubles) the JSON keeps the SHA-256 of NVIDIA's
output. For normal and log-normal cases it keeps the first 256 values, since
NVIDIA's CPU host generator evaluates Box-Muller with libm while the device
path (used here) uses CUDA intrinsics. Cases recorded as limits (Poisson,
XORWOW PSEUDO_SEEDED, MT19937, scrambled Sobol) are left out.
"""

import base64
import hashlib
import json
import re
import sys
from pathlib import Path

LIMIT_TYPES = {142, 202, 204}
EXACT = {"u32", "u64", "unif", "unifd", "u32split"}
CLOSE = {"norm", "normd", "lnorm", "lnormd"}


def main(src, out):
    src = Path(src)
    cases = {}
    for line in (src / "cases.txt").read_text().splitlines():
        m = re.match(r"(t(\d+)_o(\d+)_s(\d+)_x(\d+)_d(\d+)_(\w+?)_n(\d+)) (\w+) (-?\d+)", line)
        if not m:
            continue
        name, t, o, s, x, d, fn, n, stage, status = m.groups()
        t, o, status = int(t), int(o), int(status)
        entry = {"type": t, "ordering": o, "seed": int(s), "offset": int(x), "dims": int(d), "fn": fn, "n": int(n)}
        if status:
            entry.update(stage=stage, status=status)  # NVIDIA refused this combination
            cases[name] = entry
            continue
        if t in LIMIT_TYPES or (t == 101 and o == 102) or fn.startswith("pois"):
            continue
        data = (src / f"{name}.bin").read_bytes()
        if fn in EXACT:
            entry["sha256"] = hashlib.sha256(data).hexdigest()
        elif fn in CLOSE:
            width = 8 if fn.endswith("d") else 4
            entry["head"] = base64.b64encode(data[: 256 * width]).decode()
        cases[name] = entry
    tables = {name: hashlib.sha256((src / f"{name}.bin").read_bytes()).hexdigest()
              for name in ("dirvec32_101", "dirvec64_103")}  # JOEKUO6, which the Joe-Kuo data reproduces
    Path(out).write_text(json.dumps({"source": "NVIDIA libcurand 10.3.9 host generators", "cases": cases,
                                     "tables": tables},
                                    indent=0, sort_keys=True))
    print(len(cases), "cases")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
