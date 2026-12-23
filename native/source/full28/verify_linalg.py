"""P2.7 27-E: dense linear algebra on the GPU matches CPU.

Slice 1: LU, Cholesky and triangular solves. Slice 2: QR, Householder
products and least squares. Slice 3: Hermitian eigensolvers and SVD (every
cuSOLVER driver). Slice 4: symmetric LDL^T.

Exercises the local cuSOLVER (cusolver.cu) and cuBLAS solver entry points
(blas_solve.cu) through torch.linalg in float32, float64, complex64 and
complex128, for single and batched matrices, including the errors PyTorch
raises for singular and non-positive-definite inputs.
"""

import torch

torch.manual_seed(27)
torch.set_num_threads(2)
DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]
SHAPES = [(5, 5), (3, 6, 6), (2, 3, 4, 4), (1, 33, 33)]
checks = 0


def tol(dtype):
    return (2e-3, 2e-3) if dtype in (torch.float32, torch.complex64) else (1e-9, 1e-9)


def close(gpu, cpu, dtype, what):
    global checks
    rtol, atol = tol(dtype)
    scale = max(1.0, float(cpu.abs().max()))
    torch.testing.assert_close(gpu.cpu(), cpu, rtol=rtol, atol=atol * scale, msg=lambda m: f"{what}: {m}")
    checks += 1


def well_conditioned(shape, dtype):
    n = shape[-1]
    a = torch.randn(shape, dtype=dtype)
    return a + n * torch.eye(n, dtype=dtype)


def positive_definite(shape, dtype):
    a = torch.randn(shape, dtype=dtype)
    return a @ a.mH + shape[-1] * torch.eye(shape[-1], dtype=dtype)


for dtype in DTYPES:
    for shape in SHAPES:
        name = f"{str(dtype).split('.')[-1]} {shape}"
        A = well_conditioned(shape, dtype)
        B = torch.randn(*shape[:-1], 3, dtype=dtype)
        Ag, Bg = A.cuda(), B.cuda()
        # LU family: getrf / getrs (single) or cuBLAS getrfBatched / getrsBatched.
        close(torch.linalg.solve(Ag, Bg), torch.linalg.solve(A, B), dtype, "solve " + name)
        close(torch.linalg.inv(Ag), torch.linalg.inv(A), dtype, "inv " + name)
        LU, piv = torch.linalg.lu_factor(Ag)
        close(torch.linalg.lu_solve(LU, piv, Bg), torch.linalg.solve(A, B), dtype, "lu_solve " + name)
        close(torch.linalg.lu_solve(LU, piv, Bg, adjoint=True), torch.linalg.solve(A.mH, B),
              dtype, "lu_solve adjoint " + name)
        P, L, U = torch.linalg.lu(Ag)
        close(P @ L @ U, A, dtype, "lu reconstruct " + name)
        # slogdet: det itself overflows FP32 for the 33 x 33 case.
        sign_g, log_g = torch.linalg.slogdet(Ag)
        sign_c, log_c = torch.linalg.slogdet(A)
        close(sign_g, sign_c, dtype, "slogdet sign " + name)
        close(log_g, log_c, torch.float64 if dtype in (torch.float64, torch.complex128) else torch.float32,
              "slogdet log " + name)
        # Cholesky: potrf / potrs (single, batched and 64-bit generic forms).
        H = positive_definite(shape, dtype)
        Hg = H.cuda()
        for upper in (False, True):
            close(torch.linalg.cholesky(Hg, upper=upper), torch.linalg.cholesky(H, upper=upper),
                  dtype, f"cholesky upper={upper} " + name)
            Lc = torch.linalg.cholesky(Hg, upper=upper)
            close(torch.cholesky_solve(Bg, Lc, upper=upper), torch.linalg.solve(H, B), dtype,
                  f"cholesky_solve upper={upper} " + name)
        # Triangular solves: cuBLAS trsm / trsmBatched.
        T = A.triu()
        for upper in (True, False):
            M = T if upper else T.mH
            for left in (True, False):
                for unit in (False, True):
                    rhs = B if left else B.mT
                    want = torch.linalg.solve_triangular(M, rhs, upper=upper, left=left,
                                                         unitriangular=unit)
                    got = torch.linalg.solve_triangular(M.cuda(), rhs.cuda(), upper=upper,
                                                        left=left, unitriangular=unit)
                    close(got, want, dtype, f"solve_triangular upper={upper} left={left} "
                          f"unit={unit} " + name)

# Errors: PyTorch reports the cuSOLVER info codes.
for dtype in DTYPES:
    singular = torch.zeros(4, 4, dtype=dtype, device="cuda")
    singular[0, 0] = 1
    try:
        torch.linalg.solve(singular, torch.ones(4, 1, dtype=dtype, device="cuda"))
        raise AssertionError("singular solve did not raise")
    except RuntimeError as e:
        assert "singular" in str(e).lower(), e
    _, info = torch.linalg.cholesky_ex(-torch.eye(3, dtype=dtype, device="cuda"))
    assert int(info) == 1, info
    _, _, info = torch.linalg.lu_factor_ex(singular)
    assert int(info) == 2, info
    checks += 3
torch.cuda.synchronize()
slice1 = checks


def orthonormal(Q, dtype, what):
    eye = torch.eye(Q.shape[-1], dtype=dtype).expand(*Q.shape[:-2], -1, -1)
    close(Q.mH @ Q, eye, dtype, what + " orthonormal")


# Slice 2: QR (geqrf, orgqr/ungqr, ormqr/unmqr, cuBLAS geqrfBatched) and gels.
QR_SHAPES = [(6, 4), (4, 6), (5, 5), (3, 7, 5), (2, 4, 9)]
for dtype in DTYPES:
    for shape in QR_SHAPES:
        name = f"{str(dtype).split('.')[-1]} {shape}"
        A = torch.randn(shape, dtype=dtype)
        Ag = A.cuda()
        for mode in ("reduced", "complete", "r"):
            Qc, Rc = torch.linalg.qr(A, mode=mode)
            Qg, Rg = torch.linalg.qr(Ag, mode=mode)
            close(Rg, Rc, dtype, f"qr {mode} R " + name)
            if mode != "r":
                close(Qg, Qc, dtype, f"qr {mode} Q " + name)
        a_c, tau_c = torch.geqrf(A)
        a_g, tau_g = torch.geqrf(Ag)
        close(a_g, a_c, dtype, "geqrf " + name)
        close(tau_g, tau_c, dtype, "geqrf tau " + name)
        k = min(shape[-2], shape[-1])  # householder_product needs rows >= columns
        close(torch.linalg.householder_product(a_g[..., :k], tau_g),
              torch.linalg.householder_product(a_c[..., :k], tau_c), dtype,
              "householder_product " + name)
        C = torch.randn(*shape[:-2], shape[-2], 3, dtype=dtype)
        for transpose in (False, True):
            close(torch.ormqr(a_g, tau_g, C.cuda(), left=True, transpose=transpose),
                  torch.ormqr(a_c, tau_c, C, left=True, transpose=transpose), dtype,
                  f"ormqr left transpose={transpose} " + name)
            D = torch.randn(*shape[:-2], 2, shape[-2], dtype=dtype)
            close(torch.ormqr(a_g, tau_g, D.cuda(), left=False, transpose=transpose),
                  torch.ormqr(a_c, tau_c, D, left=False, transpose=transpose), dtype,
                  f"ormqr right transpose={transpose} " + name)
        if shape[-2] >= shape[-1]:  # gels: tall, full rank
            B = torch.randn(*shape[:-1], 2, dtype=dtype)
            close(torch.linalg.lstsq(Ag, B.cuda()).solution, torch.linalg.lstsq(A, B).solution,
                  dtype, "lstsq gels " + name)
slice2 = checks - slice1

# Slice 3: eigh (syevd/syevj/batched/X forms) and svd (gesvd/gesvdj/gesvdjBatched/gesvda).
for dtype in DTYPES:
    real = torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
    for shape in [(5, 5), (3, 6, 6), (1, 17, 17), (4, 2, 3, 3)]:
        name = f"{str(dtype).split('.')[-1]} {shape}"
        X = torch.randn(shape, dtype=dtype)
        H = X + X.mH
        Hg = H.cuda()
        for uplo in ("L", "U"):
            w, V = torch.linalg.eigh(Hg, UPLO=uplo)
            close(w, torch.linalg.eigvalsh(H), real, f"eigh {uplo} values " + name)
            close(Hg @ V, (V * w.unsqueeze(-2).to(dtype)).cpu(), dtype,
                  f"eigh {uplo} vectors " + name)
            orthonormal(V.cpu(), dtype, f"eigh {uplo} " + name)
        close(torch.linalg.eigvalsh(Hg), torch.linalg.eigvalsh(H), real, "eigvalsh " + name)
    for shape in [(6, 4), (4, 6), (5, 5), (3, 7, 3), (2, 3, 8), (2, 2, 9, 4)]:
        name = f"{str(dtype).split('.')[-1]} {shape}"
        A = torch.randn(shape, dtype=dtype)
        Ag = A.cuda()
        want = torch.linalg.svdvals(A)
        drivers = [None, "gesvd", "gesvdj"] + (["gesvda"] if shape[-2] >= shape[-1] else [])
        for driver in drivers:
            for full in (False, True):
                if driver == "gesvda" and full:
                    continue  # gesvda computes the economy factorization only
                U, Sv, Vh = torch.linalg.svd(Ag, full_matrices=full, driver=driver)
                tag = f"svd driver={driver} full={full} " + name
                close(Sv, want, real, tag + " values")
                k = Sv.shape[-1]
                close((U[..., :k] * Sv.unsqueeze(-2).to(dtype)) @ Vh[..., :k, :], A, dtype,
                      tag + " reconstruct")
                orthonormal(U.cpu(), dtype, tag + " U")
                orthonormal(Vh.mH.cpu(), dtype, tag + " V")
        close(torch.linalg.svdvals(Ag), want, real, "svdvals " + name)
# Large matrices: the upstream test_det_logdet_slogdet case (512 x 512 double SVD)
# stalled the GPU when every rotation ran inside one long kernel.
big = torch.randn(512, 512, dtype=torch.float64)
Ub, Sb, Vhb = torch.linalg.svd(big.cuda())
close(Sb, torch.linalg.svdvals(big), torch.float64, "svd 512 values")
close((Ub * Sb.unsqueeze(-2)) @ Vhb, big, torch.float64, "svd 512 reconstruct")
sym = big[:256, :256] + big[:256, :256].mT
wb, Vb = torch.linalg.eigh(sym.cuda())
close(wb, torch.linalg.eigvalsh(sym), torch.float64, "eigh 256 values")
close(sym.cuda() @ Vb, (Vb * wb.unsqueeze(-2)).cpu(), torch.float64, "eigh 256 vectors")
slice3 = checks - slice1 - slice2

# Slice 4: symmetric indefinite LDL^T (sytrf, Xsytrs).
for dtype in DTYPES:
    for shape in [(5, 5), (3, 8, 8), (1, 13, 13)]:
        name = f"{str(dtype).split('.')[-1]} {shape}"
        X = torch.randn(shape, dtype=dtype)
        Sym = X + X.mT  # symmetric (not Hermitian) and indefinite
        B = torch.randn(*shape[:-1], 3, dtype=dtype)
        LDc, pc = torch.linalg.ldl_factor(Sym)
        LDg, pg = torch.linalg.ldl_factor(Sym.cuda())
        close(LDg, LDc, dtype, "ldl_factor " + name)
        assert torch.equal(pg.cpu(), pc), "ldl pivots " + name
        close(torch.linalg.ldl_solve(LDg, pg, B.cuda()), torch.linalg.solve(Sym, B), dtype,
              "ldl_solve " + name)
        checks += 1
# E-1: large inputs that previously ran as one long kernel per matrix.
for dtype in (torch.float64, torch.complex128):
    X = torch.randn(600, 600, dtype=dtype)
    Sym = X + X.mT
    B = torch.randn(600, 2, dtype=dtype)
    for hermitian_upper in (False, True):
        LD, piv = torch.linalg.ldl_factor(Sym.cuda()) if not hermitian_upper else \
            torch.linalg.ldl_factor(Sym.cuda().mT.contiguous().mT)
        close(torch.linalg.ldl_solve(LD, piv, B.cuda()), torch.linalg.solve(Sym, B), dtype,
              "ldl 600 " + str(dtype))
    A = torch.randn(4, 700, 300, dtype=dtype)  # batched lstsq: cuBLAS gelsBatched
    Bb = torch.randn(4, 700, 3, dtype=dtype)
    close(torch.linalg.lstsq(A.cuda(), Bb.cuda()).solution, torch.linalg.lstsq(A, Bb).solution,
          dtype, "lstsq batched 4x700x300 " + str(dtype))
# E-7: Householder norms are scaled, so columns near underflow (rank-deficient
# inputs drive trailing columns toward 1e-300) neither vanish nor turn into NaN.
for dtype in DTYPES:
    for scale in (1e-170, 1e-300) if dtype in (torch.float64, torch.complex128) else (1e-25, 1e-37):
        X = torch.randn(30, 5, dtype=dtype) * scale
        Q, R = torch.linalg.qr(X.cuda())
        close(Q.mH @ Q, torch.eye(5, dtype=dtype), dtype, f"qr orthogonality at {scale:.0e} {dtype}")
        close((Q @ R) / scale, X / scale, dtype, f"qr reconstruction at {scale:.0e} {dtype}")
# Rank 3 with 200 columns: the trailing reflectors work on noise that shrinks
# by about 1e-16 per column, deep into the subnormal range. Norm, beta and v
# must share one power-of-two scale there, or Q loses orthogonality (and
# complex division overflows to Inf).
for dtype in (torch.float64, torch.complex128):
    X = torch.randn(400, 3, dtype=dtype) @ torch.randn(3, 200, dtype=dtype)
    Q, R = torch.linalg.qr(X.cuda())
    assert torch.isfinite(Q).all() and torch.isfinite(R).all(), f"rank-deficient qr finite {dtype}"
    close(Q.mH @ Q, torch.eye(200, dtype=dtype), dtype, f"rank-deficient qr orthogonality {dtype}")
    close(Q @ R, X, dtype, f"rank-deficient qr reconstruction {dtype}")
slice4 = checks - slice1 - slice2 - slice3
torch.cuda.synchronize()
print(f"{checks} dense linear algebra checks matched CPU: {slice1} LU/Cholesky/triangular, "
      f"{slice2} QR/least squares, {slice3} eigensolver/SVD, {slice4} LDL^T and E-7 scaling")
