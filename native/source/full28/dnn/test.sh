#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
native=$(cd ../../.. && pwd)
work="$native/build/cache/torch28-full"
b="${TINYDNN_TEST_ROOT:-$work/dnn}"
py="$b/venv/bin/python"
export PATH="$b/venv/bin:$work/venv/bin:$PATH" TMPDIR="$work/tmp"
export CUDA_HOME="$native/build/cache/toolchain/cudapath" TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export EXT_BUILD=$(mktemp -d "$b/ext-XXXXXXXX")
unset TORCH_BLAS_PREFER_CUBLASLT DISABLE_ADDMM_CUDA_LT
"$py" -I -u verify_api.py
"$py" -I -u verify_version.py
"$py" -I -u verify_extended.py
"$py" -I -u verify_sequence.py
"$py" -I -u verify_recurrent.py
if [[ "$b" == "$work/dnn/clean" ]];then
  "$py" -I -u verify_missing.py
  "$py" -I -u verify_compat.py
  "$py" -I -u verify_rnn_v8.py
  "$py" -I -u ../verify_linalg.py
  "$py" -I -u ../verify_sparse.py
  "$py" -I -u ../verify_fft_half.py
  "$py" -I -u ../verify_curand.py
  "$py" -I -u ../verify_mempool.py
  "$py" -I -u ../verify_graph_build.py
  "$py" -I -u ../verify_runtime_fixes.py
  "$py" -I -u ../verify_graph_runtime.py
  "$py" -I -u ../verify_nvrtc.py
  "$py" -I -u ../verify_managed.py
  "$py" -I -u ../verify_jit_flash.py
  "$py" -I -u ../verify_ipc.py
  "$py" -I -u verify_graph.py --dynamic
  "$py" -I -u verify_pool.py
  "$py" -I -u verify_transforms.py
  "$py" -I -u verify_fx.py
  "$py" -I -u verify_packed.py
  "$py" -I -u verify_fusion.py
  "$py" -I -u verify_complex.py
  "$py" -I -u verify_ctc_lengths.py
  "$py" -I -u verify_workspace.py
  "$py" -I -u verify_layout.py
  TINYDNN_DIRECT_CONV=1 "$py" -I -u verify_layout.py
  "$py" -I -u verify_native_attention.py
  "$py" -I -u verify_nested.py
  "$py" -I -u verify_grouped.py
  CUBLAS_WORKSPACE_CONFIG=:4096:8 "$py" -I -u verify_attention_guards.py
  "$py" -I -u verify_attention_replay.py
  "$py" -I -u verify_replay.py
  "$py" -I -u verify_capture.py
else
  "$py" -I -u verify_graph.py
fi
./frontend.sh
"$py" -I -u verify_fallback.py
"$py" -I -u verify_dispatch.py
"$py" -I -u verify_layers.py
"$py" -I -u verify.py
"$py" -I -u cifar_test.py
"$py" -I -u ../verify_cuda.py
"$py" -I -u ../test_cublaslt.py
TORCH_BLAS_PREFER_CUBLASLT=1 "$py" -I -u ../test_cublaslt.py
"$py" -I -u ../test_fft.py | tee "$EXT_BUILD/fft.log"
grep -Fxq "FFT sweep: 40 passed, 0 failed" "$EXT_BUILD/fft.log"
"$py" -I -u ../test_extension.py
