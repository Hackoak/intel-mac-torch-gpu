"""P2.7 27-I: half-precision FFT on the GPU matches CPU.

cuFFT's FP16 plans (CUDA_C_16F / CUDA_R_16F) in the local cuFFT (cufft.cu):
C2C forward and inverse, R2C and C2R, ranks 1 to 3, batched and strided
inputs, every norm mode. Data is converted to FP32 at gather and scatter and
transformed in FP32. PyTorch itself limits half-precision FFT to power-of-two
sizes and rejects bfloat16; both refusals are checked to still come from
PyTorch, not from cuFFT.
"""

import torch

torch.manual_seed(27)
checks = 0


def close(gpu, ref, what):
    global checks
    got = gpu.cpu().to(ref.dtype)
    scale = max(1.0, float(ref.abs().max()))
    err = float((got - ref).abs().max()) / scale
    assert err < 4e-3, f"{what}: relative error {err:.2e}"
    checks += 1


for rank, shape in [(1, (5, 64)), (1, (3, 1)), (1, (2, 512)), (2, (3, 16, 32)), (3, (2, 8, 4, 16))]:
    dims = tuple(range(-rank, 0))
    for norm in ("backward", "ortho", "forward"):
        name = f"rank {rank} {shape} {norm}"
        z = torch.randn(shape, dtype=torch.complex64).to(torch.complex32)
        zr = z.to(torch.complex128)
        close(torch.fft.fftn(z.cuda(), dim=dims, norm=norm), torch.fft.fftn(zr, dim=dims, norm=norm), "fftn " + name)
        close(torch.fft.ifftn(z.cuda(), dim=dims, norm=norm), torch.fft.ifftn(zr, dim=dims, norm=norm),
              "ifftn " + name)
        x = torch.randn(shape).half()
        xr = x.double()
        spectrum = torch.fft.rfftn(x.cuda(), dim=dims, norm=norm)
        close(spectrum, torch.fft.rfftn(xr, dim=dims, norm=norm), "rfftn " + name)
        last = shape[-1]
        close(torch.fft.irfftn(spectrum, s=shape[-rank:], dim=dims, norm=norm),
              torch.fft.irfftn(spectrum.cpu().to(torch.complex128), s=shape[-rank:], dim=dims, norm=norm),
              "irfftn " + name)
        assert last >= 1
# Strided and transposed inputs go through the advanced-layout plan.
x = torch.randn(8, 256).half()
close(torch.fft.rfft(x.cuda()[:, ::2]), torch.fft.rfft(x[:, ::2].double()), "rfft strided")
z = torch.randn(32, 16, dtype=torch.complex64).to(torch.complex32)
close(torch.fft.fft(z.cuda().mT), torch.fft.fft(z.mT.to(torch.complex128)), "fft transposed")
close(torch.fft.hfft(z.cuda(), n=32), torch.fft.hfft(z.to(torch.complex128), n=32), "hfft")
# Refusals stay PyTorch's own.
for bad, what in [(torch.randn(4, 48).half(), "non-power-of-two"), (torch.randn(4, 64).bfloat16(), "bfloat16")]:
    try:
        torch.fft.rfft(bad.cuda())
    except RuntimeError as e:
        assert "cuFFT error" not in str(e) and "CUFFT" not in str(e), f"{what}: {e}"
        checks += 1
    else:
        raise AssertionError(f"{what} half FFT unexpectedly ran")
torch.cuda.synchronize()
print(f"{checks} half-precision FFT checks matched CPU")
