#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
w="$(cd ../../.. && pwd)/build/cache/torch28-full"
export TINYDNN_TEST_ROOT="$w/dnn/clean"
d="$TINYDNN_TEST_ROOT"
py="$d/venv/bin/python"
[[ -x "$py" ]]
if [[ ! -e "$d/test-deps" ]]; then ln -s "$w/dnn/test-deps" "$d/test-deps";fi
"$py" -I verify_checklist.py
"$py" -I verify_clean.py
"$py" -I verify_scaled.py 2>&1 | tee "$d/scaled.log"
./test.sh 2>&1 | tee "$d/suite.log"
"$py" -I report.py
./upstream.sh > "$d/upstream.log" 2>&1
./upstream.sh --extra > "$d/extra.log" 2>&1
"$py" -I verify_abi.py
"$py" -I verify_update.py 2>&1 | tee "$d/update.log"
"$py" -I -u verify_full_attention.py 2>&1 | tee "$d/attention.log"
"$py" -I verify_evidence.py
"$py" -I - "$d" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
for log in ("scaled", "suite", "upstream", "extra"):
    messages=(d/(log+".log")).read_text().lower()
    for warning in ("happened during a capture and were not recorded","cuda graph is empty"):
        assert warning not in messages, (log, warning)
local=json.loads((d/'tinycudnn28.json').read_text())
upstream=json.loads((d/'upstream-tests.json').read_text())
extra=json.loads((d/'extra-tests.json').read_text())
imports=json.loads((d/'clean-imports.json').read_text())
assert local["dylib_sha256"] == upstream["library_sha256"] == extra["library_sha256"] == imports["library_sha256"]
assert extra["ran"] >= 11 and extra["passed"] >= 3 and not extra["errors"] and not extra["failures"]
assert upstream['unexpected_successes']==['test_convolution.TestConvolutionNN.test_conv_cudnn_memory_layout_dominance']
assert not upstream['expected_failures']
assert not upstream['failures'] and not upstream['errors'] and upstream['passed'] >= 98
for source,target in [('abi-inventory','tinycudnn28-clean-abi'),('full-attention','tinycudnn28-clean-attention'),('extra-tests','tinycudnn28-clean-extra'),('clean-imports','tinycudnn28-clean-imports'),('tinycudnn28','tinycudnn28-clean'),('upstream-tests','tinycudnn28-clean-tests')]:
    (Path('../../../results')/(target+'.json')).write_bytes((d/(source+'.json')).read_bytes())
print('Clean wheel and selected PyTorch tests verified')
PY
