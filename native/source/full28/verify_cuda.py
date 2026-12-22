"""Acceptance test for the CUDA-enabled PyTorch 2.8 wheel on Intel macOS.

Run in a fresh virtual environment with only the wheel and NumPy installed:
    python -I native/source/full28/verify_cuda.py
Stock `import torch`: no torch_macuda import, no patches, no environment.
Each group runs under a guard, so an exception is reported as a FAIL line and
the run continues. Attention runs in a subprocess with a timeout, since a GPU
hang would leave this process unusable.
"""

import subprocess
import sys
import time
import traceback

import torch

failures = 0
passes = 0


def check(ok, label):
    global failures, passes
    failures += not ok
    passes += bool(ok)
    print(("PASS " if ok else "FAIL ") + label, flush=True)


def group(name, fn):
    try:
        fn()
    except Exception as ex:  # noqa: BLE001 - report and continue
        check(False, f"{name}: {type(ex).__name__}: {str(ex).splitlines()[0][:110]}")
        traceback.print_exc(limit=1, file=sys.stderr)


def close(g, r, tol):
    e = (g.detach().cpu().to(r.dtype) - r).abs().max().item()
    return e, e <= tol * max(1.0, r.abs().max().item())


print("torch", torch.__version__, "from", torch.__file__)
assert "torch_macuda" not in sys.modules
check(torch.backends.cuda.is_built(), "torch built with CUDA")
check(torch.cuda.is_available(), "torch.cuda.is_available()")
print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))


def acceptance():
    torch.manual_seed(0)
    x = torch.randn(1024, 1024, device="cuda")
    t = time.time(); y = x @ x; torch.cuda.synchronize(); dt = time.time() - t
    e, ok = close(y.double(), x.cpu().double() @ x.cpu().double(), 1e-5)  # FP32 sums of 1024 terms
    check(x.is_cuda and y.is_cuda and ok, f"x @ x 1024x1024 on cuda vs CPU float64 (max error {e:.2e}, {dt*1e3:.1f} ms)")


def elementwise_blas():
    torch.manual_seed(1)
    a = torch.randn(4097, 33, device="cuda"); cpu = a.cpu()
    cases = {
        "silu": (torch.nn.functional.silu(a), torch.nn.functional.silu(cpu), 1e-5),
        "exp*tanh": (a.exp() * a.tanh(), cpu.exp() * cpu.tanh(), 1e-5),
        "sum(dim=0)": (a.sum(0), cpu.sum(0), 1e-5),
        "softmax(dim=1)": (a.softmax(1), cpu.softmax(1), 1e-5),
        "sort(dim=0) (CUB)": (a.sort(0).values, cpu.sort(0).values, 0),
        "cumsum(dim=0)": (a.cumsum(0), cpu.cumsum(0), 1e-5),
        "mv contiguous": (a.t() @ a[:, 0].contiguous(), cpu.t() @ cpu[:, 0].contiguous(), 1e-5),
        "mv strided incx=33": (a.t() @ a[:, 0], cpu.t() @ cpu[:, 0], 1e-5),
        "dot strided": (torch.dot(a[:, 1], a[:, 2]), torch.dot(cpu[:, 1], cpu[:, 2]), 1e-5),
        "mm transposed operand": (a.t() @ a, cpu.t() @ cpu, 1e-5),
        "bmm": (torch.bmm(a[:4096].view(16, 256, 33), a[:4096].view(16, 33, 256)),
                torch.bmm(cpu[:4096].view(16, 256, 33), cpu[:4096].view(16, 33, 256)), 1e-5),
        "conv2d": (torch.nn.functional.conv2d(a[:512].view(4, 4, 32, 33), a[:72].reshape(-1)[:144].view(4, 4, 3, 3), padding=1),
                   torch.nn.functional.conv2d(cpu[:512].view(4, 4, 32, 33), cpu[:72].reshape(-1)[:144].view(4, 4, 3, 3), padding=1), 1e-5),
        "index_select": (a.index_select(0, torch.arange(0, 4097, 7, device="cuda")),
                         cpu.index_select(0, torch.arange(0, 4097, 7)), 0),
    }
    for name, (g, r, tol) in cases.items():
        e, ok = close(g, r, tol)
        check(ok, f"{name} matches CPU (max error {e:.2e})")
    h = (a[:256, :32].half() @ a[256:288, :32].t().half().contiguous()).float().cpu()
    e, ok = close(h, cpu[:256, :32] @ cpu[256:288, :32].t(), 5e-3)
    check(ok, f"float16 matmul vs FP32 CPU (max error {e:.2e})")


def float64_complex():
    for dt, tol in ((torch.float64, 1e-12), (torch.complex64, 1e-5), (torch.complex128, 1e-12)):
        p = torch.randn(70, 45, dtype=dt, device="cuda"); P = p.cpu()
        q = torch.randn(45, 33, dtype=dt, device="cuda"); Q = q.cpu()
        g = torch.cat([(p @ q).flatten(), (p.mH @ p).flatten(), p.t() @ p[:, 3], torch.vdot(p[:, 1], p[:, 2]).reshape(1)])
        r = torch.cat([(P @ Q).flatten(), (P.mH @ P).flatten(), P.t() @ P[:, 3], torch.vdot(P[:, 1], P[:, 2]).reshape(1)])
        e, ok = close(g, r, tol)
        check(ok, f"{str(dt).split('.')[1]} mm, A^H A, strided mv, vdot match CPU (max error {e:.2e})")


def cublaslt_linear():
    for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 3e-2), (torch.float64, 1e-12)):
        torch.manual_seed(2)
        lin = torch.nn.Linear(37, 23).to(dt); ref = torch.nn.Linear(37, 23).double(); ref.load_state_dict(lin.state_dict())
        x = torch.randn(51, 37, dtype=dt)
        xg = x.clone().cuda().requires_grad_(); xc = x.clone().double().requires_grad_()
        lin = lin.cuda(); yg = lin(xg); yc = ref(xc)
        yg.sum().backward(); yc.sum().backward()
        errs = [close(yg, yc, tol), close(lin.weight.grad, ref.weight.grad, tol),
                close(lin.bias.grad, ref.bias.grad, tol), close(xg.grad, xc.grad, tol)]
        check(all(ok for _, ok in errs), f"{str(dt).split('.')[1]} nn.Linear+bias fwd/dW/db/dx (cuBLASLt) match CPU (max error {max(e for e, _ in errs):.2e})")
    c, a, b = torch.randn(17, device="cuda"), torch.randn(29, 41, device="cuda"), torch.randn(41, 17, device="cuda")
    r = c.cpu().double() + a.cpu().double() @ b.cpu().double()
    e1, ok1 = close(torch._addmm_activation(c, a, b).double(), torch.relu(r), 1e-5)
    e2, ok2 = close(torch._addmm_activation(c, a, b, use_gelu=True).double(), torch.nn.functional.gelu(r, approximate="tanh"), 1e-5)
    check(ok1 and ok2, f"cuBLASLt relu/gelu epilogues match CPU (max error {max(e1, e2):.2e})")


def fft():
    for dt, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
        z = torch.randn(6, 1000, dtype=dt, device="cuda"); Z = z.cpu()
        w = torch.randn(3, 16, 24, dtype=dt, device="cuda"); Wc = w.cpu()
        g = [torch.fft.rfft(z), torch.fft.irfft(torch.fft.rfft(z)), torch.fft.fft(torch.complex(z, z)[:, :512]),
             torch.fft.rfftn(w), torch.fft.fft(z.t(), dim=1)]
        r = [torch.fft.rfft(Z), torch.fft.irfft(torch.fft.rfft(Z)), torch.fft.fft(torch.complex(Z, Z)[:, :512]),
             torch.fft.rfftn(Wc), torch.fft.fft(Z.t(), dim=1)]
        results = [close(a, b, tol) for a, b in zip(g, r)]
        check(all(ok for _, ok in results), f"{str(dt).split('.')[1]} FFT rfft/irfft n=1000, fft n=512, rfftn 3-D, strided (max error {max(e for e, _ in results):.2e})")


def training():
    torch.manual_seed(3)
    m = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.LayerNorm(64), torch.nn.Linear(64, 1)).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    X = torch.randn(1024, 16, device="cuda"); Y = X.sum(1, keepdim=True).sin()
    first = None
    for _ in range(300):
        loss = torch.nn.functional.mse_loss(m(X), Y); opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    check(loss.item() < 0.3 * first, f"MLP (Linear+bias, GELU, LayerNorm) AdamW 300 steps, loss {first:.4f} -> {loss.item():.4f}")


def event_timing():
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); h0 = time.perf_counter()
    e0.record(); torch.cuda._sleep(50_000_000); e1.record(); e1.synchronize()
    host, gpu = (time.perf_counter() - h0) * 1e3, e0.elapsed_time(e1)
    check(0.5 * host < gpu <= host * 1.05, f"cuda Event elapsed_time {gpu:.2f} ms vs host {host:.2f} ms")


ATTENTION = r'''
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.manual_seed(4)
for dt in (torch.float16, torch.bfloat16, torch.float32):
    q, k, v = (torch.randn(2, 4, 64, 64, device="cuda", dtype=dt) for _ in range(3))
    r = torch.nn.functional.scaled_dot_product_attention(q.float().cpu(), k.float().cpu(), v.float().cpu(), is_causal=True)
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        oe = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    qg = q.clone().requires_grad_()
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        torch.nn.functional.scaled_dot_product_attention(qg, k, v, is_causal=True).sum().backward()
    qc = q.float().cpu().requires_grad_()
    torch.nn.functional.scaled_dot_product_attention(qc, k.float().cpu(), v.float().cpu(), is_causal=True).sum().backward()
    tol = 2e-2 if dt != torch.float32 else 1e-4
    e = max((o.float().cpu() - r).abs().max().item(), (oe.float().cpu() - r).abs().max().item())
    eg = (qg.grad.float().cpu() - qc.grad).abs().max().item() / max(1.0, qc.grad.abs().max().item())
    print(("PASS" if e < tol and eg < tol * 5 else "FAIL"),
          f"{str(dt).split('.')[1]} SDPA default and memory-efficient kernel fwd/bwd match CPU (max error {e:.2e}, grad {eg:.2e})", flush=True)
'''


def attention():
    p = subprocess.run([sys.executable, "-I", "-c", ATTENTION], capture_output=True, text=True, timeout=300)
    lines = [l for l in p.stdout.splitlines() if l.startswith(("PASS", "FAIL"))]
    for l in lines:
        check(l.startswith("PASS"), l[5:])
    if p.returncode != 0 or len(lines) < 3:
        tail = [l for l in p.stderr.splitlines() if "Error" in l][-1:] or ["no result"]
        check(False, f"SDPA subprocess exited {p.returncode}: {tail[0][:110]}")


for name, fn in (("acceptance", acceptance), ("elementwise/BLAS", elementwise_blas),
                 ("float64/complex", float64_complex), ("cuBLASLt/nn.Linear", cublaslt_linear),
                 ("FFT", fft), ("training", training), ("event timing", event_timing)):
    group(name, fn)
try:
    attention()
except subprocess.TimeoutExpired:
    check(False, "SDPA subprocess timed out (GPU hang)")

print(f"{passes} passed, {failures} failed")
print("ALL PASS" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
