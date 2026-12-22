import torch
torch.manual_seed(0)
fails = n_ok = 0
def chk(name, g, r, tol):
    global fails, n_ok
    e = (g.cpu() - r).abs().max().item(); m = r.abs().max().item()
    ok = e <= tol * max(1.0, m); fails += not ok; n_ok += ok
    if not ok: print("FAIL", name, f"rel err {e/max(1.0,m):.1e}")
for dt, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
    nm = str(dt).split('.')[1]
    for n in (8, 1024, 12, 1000):
        x = torch.randn(5, n, dtype=dt, device="cuda"); X = x.cpu()
        c = torch.complex(x, torch.randn_like(x)); C = c.cpu()
        chk(f"{nm} fft {n}", torch.fft.fft(c), torch.fft.fft(C), tol)
        chk(f"{nm} ifft {n}", torch.fft.ifft(c), torch.fft.ifft(C), tol)
        chk(f"{nm} rfft {n}", torch.fft.rfft(x), torch.fft.rfft(X), tol)
        chk(f"{nm} irfft {n}", torch.fft.irfft(torch.fft.rfft(x)), torch.fft.irfft(torch.fft.rfft(X)), tol)
    y = torch.randn(3, 16, 24, dtype=dt, device="cuda"); Y = y.cpu()
    chk(f"{nm} fft2", torch.fft.fft2(y), torch.fft.fft2(Y), tol)
    chk(f"{nm} rfftn", torch.fft.rfftn(y), torch.fft.rfftn(Y), tol)
    chk(f"{nm} irfftn", torch.fft.irfftn(torch.fft.rfftn(y), s=y.shape), torch.fft.irfftn(torch.fft.rfftn(Y), s=Y.shape), tol)
    z = torch.randn(64, 40, dtype=dt, device="cuda"); Z = z.cpu()
    chk(f"{nm} strided", torch.fft.fft(z.t(), dim=1), torch.fft.fft(Z.t(), dim=1), tol)
print(f"FFT sweep: {n_ok} passed, {fails} failed")
