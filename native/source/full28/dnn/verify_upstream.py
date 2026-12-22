"""Run upstream operator tests from the pinned checkout against the imported wheel."""

import hashlib
import importlib.util
import json
import os
import re
import sys
import unittest
from pathlib import Path

import torch

work = Path(__file__).resolve().parents[3] / "build/cache/torch28-full"
root = work / "src/test"
torch.set_num_threads(2)
assert torch._C._cudnn.implementation == "TinyDNN"
sys.path.append(str(root))
pattern = re.compile(
    r"test_(?:.*cudnn|rnn_retain_variables|grid_sample_half_precision|grid_sample_bfloat16_precision|rnn_fused|affine_grid_backward_cl_cf_consistency|grid_sample_error_checking|affine_grid_error_checking|ctc_loss_cuda|dropout_cuda)",
    re.I,
)
suite = unittest.TestSuite()
extra = "--extra" in sys.argv
paths = (
    ("test_cuda.py", "test_transformers.py")
    if extra
    else ("test_nn.py", "nn/test_convolution.py", "nn/test_dropout.py")
)
for path in paths:
    spec = importlib.util.spec_from_file_location(Path(path).stem, root / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for cls in vars(module).values():
        if (
            not isinstance(cls, type)
            or not issubclass(cls, unittest.TestCase)
            or cls.__module__ != module.__name__
        ):
            continue
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(cls)
        for t in tests:
            if pattern.match(t._testMethodName):
                suite.addTest(t)
names = [t.id() for t in suite]
print("Selected", len(names), flush=True)
if "--list" in sys.argv:
    print(*names, sep="\n")
    sys.exit()
assert len(names) >= (11 if extra else 106), len(names)
result = unittest.TextTestRunner(verbosity=2).run(suite)
installed = Path(torch.__file__).parent / "lib/libtinycudnn.dylib"
report = {
    "library_sha256": hashlib.sha256(installed.read_bytes()).hexdigest(),
    "torch": torch.__version__,
    "backend": torch.backends.cudnn.version(),
    "tests": names,
    "ran": result.testsRun,
    "passed": result.testsRun
    - sum(
        map(
            len,
            (
                result.skipped,
                result.expectedFailures,
                result.unexpectedSuccesses,
                result.failures,
                result.errors,
            ),
        )
    ),
    "implementation": torch._C._cudnn.implementation,
    "source": "ba56102",
    "expected_failures": [t.id() for t, _ in result.expectedFailures],
    "unexpected_successes": [t.id() for t in result.unexpectedSuccesses],
    "skipped": {t.id(): s for t, s in result.skipped},
    "failures": [t.id() for t, _ in result.failures],
    "errors": [t.id() for t, _ in result.errors],
}
(
    Path(os.environ.get("TINYDNN_TEST_ROOT", work / "dnn"))
    / ("extra-tests.json" if extra else "upstream-tests.json")
).write_text(json.dumps(report, indent=2) + "\n")
assert result.testsRun == len(names)
if os.environ.get("TINYDNN_TEST_ROOT") and not extra:
    # Leave the pinned suite and its expectedFailure decorator intact. Require
    # this exact XPASS and reject a regression to the historical XFAIL.
    layout = (
        "test_convolution.TestConvolutionNN.test_conv_cudnn_memory_layout_dominance"
    )
    assert not (result.failures or result.errors or result.expectedFailures)
    assert report["unexpected_successes"] == [layout], report["unexpected_successes"]
    print("Required layout XPASS confirmed. Raw unittest summary retained above.")
else:
    assert result.wasSuccessful()
