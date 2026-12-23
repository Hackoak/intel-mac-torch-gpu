"""P2.7 27-F: sparse operations on the GPU match CPU.

Slice 1: sparse @ dense products (cuSPARSE SpMM and SpMV) for CSR, CSC, COO
and batched COO, 32- and 64-bit indices, row- and column-major dense
operands, alpha/beta, in half, bfloat16, float32, float64, complex64 and
complex128. Slice 2: sparse @ sparse (SpGEMM), sparse + sparse (csrgeam2)
and sampled_addmm (SDDMM). Slice 3: triangular solves with CSR (SpSV, SpSM)
and block-sparse BSR (bsrmv, bsrmm, bsrsv2, bsrsm2, including the zero-pivot
NaN result). Slice 4: entry points PyTorch exports but does not reach from
Python (transposed operands, 1-based and 32-bit indices, csrsort,
coosortByRow, identity permutation), called through ctypes on the library
PyTorch loaded, plus sparse svd_lowrank.
"""

import ctypes

import torch

torch.manual_seed(27)
torch.set_num_threads(2)
DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]
HALF = [torch.float16, torch.bfloat16]
INDEX = [torch.int32, torch.int64]
checks = 0


def tol(dtype):
    return {torch.float16: 2e-2, torch.bfloat16: 1e-1, torch.float32: 1e-4,
            torch.complex64: 1e-4}.get(dtype, 1e-10)


def close(gpu, cpu, dtype, what):
    global checks
    if gpu.layout != torch.strided:
        gpu = gpu.to_dense()
    if cpu.layout != torch.strided:
        cpu = cpu.to_dense()
    t = tol(dtype)
    scale = max(1.0, float(cpu.abs().max())) if cpu.numel() else 1.0
    torch.testing.assert_close(gpu.cpu().to(cpu.dtype), cpu, rtol=t, atol=t * scale,
                               msg=lambda m: f"{what}: {m}")
    checks += 1


def sprand(*shape, dtype=torch.float64, density=0.3):
    if dtype in HALF:
        a = torch.randn(*shape)
    else:
        a = torch.randn(*shape, dtype=dtype)
    keep = torch.rand(*shape) < density
    return (a * keep).to(dtype)


def csr(a, index):
    s = a.to_sparse_csr()
    return torch.sparse_csr_tensor(s.crow_indices().to(index), s.col_indices().to(index), s.values(),
                                   s.shape).cuda()


def ref(dtype):  # CPU reference dtype (half types are checked against float)
    return torch.float32 if dtype in HALF else dtype


# ---- Slice 1: sparse @ dense -------------------------------------------------------
for dtype in DTYPES + HALF:
    A = sprand(41, 29, dtype=dtype)
    B = torch.randn(29, 7).to(dtype)
    v = torch.randn(29).to(dtype)
    Ar, Br, vr = A.to(ref(dtype)), B.to(ref(dtype)), v.to(ref(dtype))
    for index in INDEX:
        S = csr(A, index)
        name = f"{dtype} {index}"
        close(S @ B.cuda(), Ar @ Br, dtype, "csr@dense " + name)
        close(S @ B.cuda().mT.contiguous().mT, Ar @ Br, dtype, "csr@dense(col-major) " + name)
        close(S @ v.cuda(), Ar @ vr, dtype, "csr@vec " + name)
        if dtype in HALF:
            continue
        C = torch.randn(7, 41, dtype=dtype)
        Cg = C.cuda().mT  # column-major result, beta != 0 reads it
        close(torch.addmm(Cg, S, B.cuda(), beta=0.5, alpha=2.0), 0.5 * C.mT + 2.0 * (A @ B), dtype,
              "addmm csr " + name)
        y = torch.randn(41, dtype=dtype)
        close(torch.addmv(y.cuda(), S, v.cuda(), beta=-1.5, alpha=0.25), -1.5 * y + 0.25 * (A @ v), dtype,
              "addmv csr " + name)
    if dtype in HALF:
        continue
    close(A.to_sparse_csc().cuda() @ B.cuda(), A @ B, dtype, "csc@dense " + str(dtype))
    D = torch.randn(5, 41, dtype=dtype)
    close(D.cuda() @ A.to_sparse_csr().cuda(), D @ A, dtype, "dense@csr " + str(dtype))
    coo = A.to_sparse().cuda()
    close(torch.sparse.mm(coo, B.cuda()), A @ B, dtype, "coo@dense " + str(dtype))
    M = torch.randn(41, 7, dtype=dtype)
    close(torch.sparse.addmm(M.cuda(), coo, B.cuda(), beta=0.5, alpha=3.0), 0.5 * M + 3.0 * (A @ B), dtype,
          "coo addmm " + str(dtype))
    if not dtype.is_complex:  # PyTorch's COO bmm accepts float32 and float64 only
        Ab = sprand(3, 41, 29, dtype=dtype)
        Bb = torch.randn(3, 29, 6, dtype=dtype)
        close(torch.bmm(Ab.to_sparse().cuda(), Bb.cuda()), Ab @ Bb, dtype, "bmm coo " + str(dtype))
# A larger product whose rows span many tiles.
A = sprand(3000, 2000, density=0.01)
B = torch.randn(2000, 33, dtype=torch.float64)
close(A.to_sparse_csr().cuda() @ B.cuda(), A @ B, torch.float64, "csr@dense 3000x2000")
slice1 = checks

# ---- Slice 2: sparse @ sparse, sparse + sparse, sampled_addmm ------------------------------
for dtype in DTYPES:
    A = sprand(37, 23, dtype=dtype)
    B = sprand(23, 31, dtype=dtype)
    A[5] = 0  # an empty row
    for index in INDEX:
        name = f"{dtype} {index}"
        close(csr(A, index) @ csr(B, index), A @ B, dtype, "csr@csr " + name)
    close(A.to_sparse_csr().cuda() @ B.to_sparse_csc().cuda(), A @ B, dtype, "csr@csc " + str(dtype))
    close(torch.sparse.mm(A.to_sparse().cuda(), B.to_sparse().cuda()), A @ B, dtype, "coo@coo " + str(dtype))
    Z = torch.zeros(23, 31, dtype=dtype)
    close(A.to_sparse_csr().cuda() @ Z.to_sparse_csr().cuda(), A @ Z, dtype, "csr@empty " + str(dtype))
    M = sprand(37, 31, dtype=dtype)  # all-sparse addmm: SpGEMM with beta * C on another pattern
    close(torch.addmm(M.to_sparse_csr().cuda(), A.to_sparse_csr().cuda(), B.to_sparse_csr().cuda(), beta=0.5,
                      alpha=2.0), 0.5 * M + 2.0 * (A @ B), dtype, "addmm all-sparse " + str(dtype))
    nan = torch.full((37, 31), float("nan"), dtype=dtype).to_sparse_csr().cuda()
    close(torch.addmm(nan, A.to_sparse_csr().cuda(), B.to_sparse_csr().cuda(), beta=0), A @ B, dtype,
          "addmm all-sparse beta=0 " + str(dtype))
    A2 = sprand(37, 23, dtype=dtype)
    close(torch.add(A.to_sparse_csr().cuda(), A2.to_sparse_csr().cuda(), alpha=2.0), A + 2.0 * A2, dtype,
          "csr+csr " + str(dtype))
    P = torch.randn(37, 5, dtype=dtype)
    Q = torch.randn(5, 23, dtype=dtype)
    mask = (A != 0).to(dtype)
    close(torch.sparse.sampled_addmm(A.to_sparse_csr().cuda(), P.cuda(), Q.cuda(), beta=0.5, alpha=2.0),
          0.5 * A + 2.0 * (P @ Q) * mask, dtype, "sampled_addmm " + str(dtype))
    Ab = torch.randn(3, 9, 8, dtype=dtype) * (torch.rand(9, 8) < 0.4)  # batched CSR shares one pattern
    Pb = torch.randn(3, 9, 4, dtype=dtype)
    Qb = torch.randn(3, 4, 8, dtype=dtype)
    close(torch.sparse.sampled_addmm(Ab.to_sparse_csr().cuda(), Pb.cuda(), Qb.cuda()),
          Ab + (Pb @ Qb) * (Ab != 0).to(dtype), dtype, "sampled_addmm batched " + str(dtype))
A = sprand(500, 400, density=0.02)
B = sprand(400, 600, density=0.02)
close(A.to_sparse_csr().cuda() @ B.to_sparse_csr().cuda(), A @ B, torch.float64, "csr@csr 500x400x600")
slice2 = checks - slice1


# ---- Slice 3: triangular solves ----------------------------------------------------
def triangle(n, dtype, upper, density=0.4):
    T = sprand(n, n, dtype=dtype, density=density)
    T = T.triu() if upper else T.tril()
    return T + 4 * torch.eye(n, dtype=dtype)


def tri_ref(T, B, upper, transpose, unit):
    M = T.mT if transpose else T
    if unit:
        M = M - torch.diag_embed(torch.diagonal(M)) + torch.eye(M.shape[-1], dtype=M.dtype)
    return torch.linalg.solve_triangular(M, B, upper=upper != transpose)


for dtype in DTYPES:
    for upper in (False, True):
        for transpose in (False, True):
            for unit in (False, True):
                T = triangle(30, dtype, upper)
                name = f"{dtype} upper={upper} T={transpose} unit={unit}"
                for k in (1, 4):
                    B = torch.randn(30, k, dtype=dtype)
                    got = torch.triangular_solve(B.cuda(), T.to_sparse_csr().cuda(), upper=upper,
                                                 transpose=transpose, unitriangular=unit).solution
                    close(got, tri_ref(T, B, upper, transpose, unit), dtype, f"csr solve k={k} " + name)
                    Tb = triangle(32, dtype, upper)
                    Bb = torch.randn(32, k, dtype=dtype)
                    got = torch.triangular_solve(Bb.cuda(), Tb.to_sparse_bsr((4, 4)).cuda(), upper=upper,
                                                 transpose=transpose, unitriangular=unit).solution
                    close(got, tri_ref(Tb, Bb, upper, transpose, unit), dtype, f"bsr solve k={k} " + name)
    for blocksize in (2, 4):
        A = sprand(24, 16, dtype=dtype)
        B = torch.randn(16, 5, dtype=dtype)
        v = torch.randn(16, dtype=dtype)
        Sb = A.to_sparse_bsr((blocksize, blocksize)).cuda()
        close(Sb @ B.cuda(), A @ B, dtype, f"bsr@dense b={blocksize} {dtype}")
        close(Sb @ v.cuda(), A @ v, dtype, f"bsr@vec b={blocksize} {dtype}")
        # Blocks stored column-major (values contiguous only after mT): CUSPARSE_DIRECTION_COLUMN.
        Sc = torch.sparse_bsr_tensor(Sb.crow_indices(), Sb.col_indices(),
                                     Sb.values().mT.contiguous().mT, Sb.shape)
        close(Sc @ B.cuda(), A @ B, dtype, f"bsr(col blocks)@dense b={blocksize} {dtype}")
        close(Sc @ v.cuda(), A @ v, dtype, f"bsr(col blocks)@vec b={blocksize} {dtype}")
# Missing diagonal block: cuSPARSE reports a zero pivot and PyTorch returns NaN.
T = triangle(16, torch.float64, False)
T[4:8, 4:8] = 0
got = torch.triangular_solve(torch.randn(16, 2, dtype=torch.float64).cuda(), T.to_sparse_bsr((4, 4)).cuda(),
                             upper=False).solution
assert torch.isnan(got).all(), "bsr zero pivot gives NaN"
checks += 1
T = triangle(400, torch.float64, False, density=0.02)
B = torch.randn(400, 3, dtype=torch.float64)
close(torch.triangular_solve(B.cuda(), T.to_sparse_csr().cuda(), upper=False).solution,
      tri_ref(T, B, False, False, False), torch.float64, "csr solve 400")
slice3 = checks - slice1 - slice2

# ---- Slice 4: direct entry points through ctypes -------------------------------------
libc = ctypes.CDLL(None)
libc._dyld_get_image_name.restype = ctypes.c_char_p
(path,) = [libc._dyld_get_image_name(i).decode() for i in range(libc._dyld_image_count())
           if b"libcusparse" in libc._dyld_get_image_name(i)]
sp = ctypes.CDLL(path)
V = ctypes.c_void_p
I64 = ctypes.c_int64
handle = V()
assert sp.cusparseCreate(ctypes.byref(handle)) == 0
assert sp.cusparseSetStream(handle, V(torch.cuda.current_stream().cuda_stream)) == 0
CUDA = {torch.float32: 0, torch.float64: 1, torch.complex64: 4, torch.complex128: 5}
IDX = {torch.int32: 2, torch.int64: 3}


def ptr(t):
    return V(t.data_ptr())


def scalar(x, dtype):
    if dtype.is_complex:
        kind = ctypes.c_float if dtype == torch.complex64 else ctypes.c_double
        return (kind * 2)(x.real, x.imag)
    return ((ctypes.c_float if dtype == torch.float32 else ctypes.c_double) * 1)(x)  # arrays pass as pointers


def check(status, what):
    assert status == 0, f"{what}: cuSPARSE status {status}"


def make_sparse(A, fmt, index, base):
    """CSR or COO descriptor for A (CPU tensor) with the given index width and base."""
    s = A.to_sparse_coo().coalesce()
    rows, cols = s.indices()
    vals = s.values().cuda()
    desc = V()
    if fmt == "csr":
        off = torch.searchsorted(rows, torch.arange(A.shape[0] + 1))
        arrays = [(off + base).to(index).cuda(), (cols + base).to(index).cuda(), vals]
        check(sp.cusparseCreateCsr(ctypes.byref(desc), I64(A.shape[0]), I64(A.shape[1]), I64(vals.numel()),
                                   ptr(arrays[0]), ptr(arrays[1]), ptr(vals), IDX[index], IDX[index], base,
                                   CUDA[A.dtype]), "CreateCsr")
    else:
        arrays = [(rows + base).to(index).cuda(), (cols + base).to(index).cuda(), vals]
        check(sp.cusparseCreateCoo(ctypes.byref(desc), I64(A.shape[0]), I64(A.shape[1]), I64(vals.numel()),
                                   ptr(arrays[0]), ptr(arrays[1]), ptr(vals), IDX[index], base, CUDA[A.dtype]),
              "CreateCoo")
    return desc, arrays


def dense_desc(X):  # column-major descriptor over X.mT storage
    desc = V()
    check(sp.cusparseCreateDnMat(ctypes.byref(desc), I64(X.shape[0]), I64(X.shape[1]), I64(X.stride(1)), ptr(X),
                                 CUDA[X.dtype], 1), "CreateDnMat")
    return desc


def op_of(A, op):
    return A if op == 0 else A.mT if op == 1 else A.mT.conj()


for dtype in DTYPES:
    A = sprand(300, 200, dtype=dtype, density=0.05)
    for fmt in ("csr", "coo"):
        for index in INDEX:
            for base in (0, 1):
                desc, keep = make_sparse(A, fmt, index, base)
                for op in (0, 1, 2):
                    rows = A.shape[1] if op else A.shape[0]
                    inner = A.shape[0] if op else A.shape[1]
                    B = torch.randn(9, inner, dtype=dtype).mT  # column-major (inner x 9)
                    C = torch.randn(9, rows, dtype=dtype).mT
                    Bg, Cg = B.cuda(), C.cuda()
                    alpha, beta = scalar(1.5, dtype), scalar(-0.5, dtype)
                    dB, dC = dense_desc(Bg), dense_desc(Cg)
                    size = ctypes.c_size_t()
                    check(sp.cusparseSpMM_bufferSize(handle, op, 0, alpha, desc, dB, beta, dC, CUDA[dtype], 0,
                                                     ctypes.byref(size)), "SpMM_bufferSize")
                    work = torch.empty(size.value, dtype=torch.uint8, device="cuda")
                    check(sp.cusparseSpMM(handle, op, 0, alpha, desc, dB, beta, dC, CUDA[dtype], 0, ptr(work)),
                          "SpMM")
                    close(Cg, 1.5 * (op_of(A, op) @ B) - 0.5 * C, dtype, f"SpMM op={op} {fmt} {index} base={base}")
                    sp.cusparseDestroyDnMat(dB), sp.cusparseDestroyDnMat(dC)
                    x = torch.randn(inner, dtype=dtype)
                    y = torch.randn(rows, dtype=dtype)
                    xg, yg = x.cuda(), y.cuda()
                    dx, dy = V(), V()
                    check(sp.cusparseCreateDnVec(ctypes.byref(dx), I64(inner), ptr(xg), CUDA[dtype]), "DnVec")
                    check(sp.cusparseCreateDnVec(ctypes.byref(dy), I64(rows), ptr(yg), CUDA[dtype]), "DnVec")
                    check(sp.cusparseSpMV_bufferSize(handle, op, alpha, desc, dx, beta, dy, CUDA[dtype], 0,
                                                     ctypes.byref(size)), "SpMV_bufferSize")
                    work = torch.empty(size.value, dtype=torch.uint8, device="cuda")
                    check(sp.cusparseSpMV(handle, op, alpha, desc, dx, beta, dy, CUDA[dtype], 0, ptr(work)), "SpMV")
                    close(yg, 1.5 * (op_of(A, op) @ x) - 0.5 * y, dtype, f"SpMV op={op} {fmt} {index} base={base}")
                    sp.cusparseDestroyDnVec(dx), sp.cusparseDestroyDnVec(dy)
                sp.cusparseDestroySpMat(desc)

# csrsort and coosortByRow on shuffled entries (32-bit, several radix passes).
m, n = 3000, 50000
for base in (0, 1):
    S = sprand(m, n, density=0.002).to_sparse_coo().coalesce()
    rows, cols = S.indices()
    nnz = rows.numel()
    shuffle = torch.randperm(nnz)
    descr = V()
    check(sp.cusparseCreateMatDescr(ctypes.byref(descr)), "CreateMatDescr")
    check(sp.cusparseSetMatIndexBase(descr, base), "SetMatIndexBase")
    # csrsort: columns shuffled within each row (rows stay in CSR order).
    within = torch.argsort(rows * n + torch.randint(0, n, (nnz,)))
    crow = (torch.searchsorted(rows, torch.arange(m + 1)) + base).int().cuda()
    colg = (cols[within] + base).int().cuda()
    perm = torch.empty(nnz, dtype=torch.int32, device="cuda")
    check(sp.cusparseCreateIdentityPermutation(handle, nnz, ptr(perm)), "IdentityPermutation")
    size = ctypes.c_size_t()
    check(sp.cusparseXcsrsort_bufferSizeExt(handle, m, n, nnz, ptr(crow), ptr(colg), ctypes.byref(size)),
          "csrsort_bufferSizeExt")
    work = torch.empty(size.value, dtype=torch.uint8, device="cuda")
    check(sp.cusparseXcsrsort(handle, m, n, nnz, descr, ptr(crow), ptr(colg), ptr(perm), ptr(work)), "csrsort")
    assert torch.equal(colg.cpu().long(), cols + base), "csrsort columns"
    assert torch.equal(within[perm.cpu().long()], torch.arange(nnz)), "csrsort permutation"
    checks += 2
    # coosortByRow: fully shuffled COO entries.
    rg = (rows[shuffle] + base).int().cuda()
    cg = (cols[shuffle] + base).int().cuda()
    check(sp.cusparseCreateIdentityPermutation(handle, nnz, ptr(perm)), "IdentityPermutation")
    check(sp.cusparseXcoosort_bufferSizeExt(handle, m, n, nnz, ptr(rg), ptr(cg), ctypes.byref(size)),
          "coosort_bufferSizeExt")
    work = torch.empty(size.value, dtype=torch.uint8, device="cuda")
    check(sp.cusparseXcoosortByRow(handle, m, n, nnz, ptr(rg), ptr(cg), ptr(perm), ptr(work)), "coosortByRow")
    assert torch.equal(rg.cpu().long(), rows + base) and torch.equal(cg.cpu().long(), cols + base), "coosort"
    assert torch.equal(shuffle[perm.cpu().long()], torch.arange(nnz)), "coosort permutation"
    # coo2csr on the sorted rows.
    out = torch.empty(m + 1, dtype=torch.int32, device="cuda")
    check(sp.cusparseXcoo2csr(handle, ptr(rg), nnz, m, ptr(out), base), "coo2csr")
    assert torch.equal(out.cpu(), crow.cpu()), "coo2csr"
    checks += 3
    sp.cusparseDestroyMatDescr(descr)
sp.cusparseDestroy(handle)
# torch.svd_lowrank on a sparse input runs sparse @ dense products (27-E's open case).
A = sprand(60, 40, density=0.2)
U, Sv, Vh = torch.svd_lowrank(A.to_sparse().cuda(), q=40, niter=4)
close(Sv, torch.linalg.svdvals(A)[:40], torch.float32, "svd_lowrank sparse")
# Complex, very sparse and rank-deficient: the upstream case that exposed E-7.
A = (torch.randn(100, 40, dtype=torch.complex128) * (torch.rand(100, 40) < 0.01))
U, Sv, Vh = torch.svd_lowrank(A.to_sparse().cuda(), q=40, niter=3)
close((U * Sv.unsqueeze(-2)) @ Vh.mH, A, torch.complex128, "svd_lowrank sparse complex rank-deficient")
slice4 = checks - slice1 - slice2 - slice3
torch.cuda.synchronize()
print(f"{checks} sparse checks matched CPU: {slice1} sparse@dense, {slice2} sparse@sparse/add/sampled, "
      f"{slice3} triangular/BSR, {slice4} direct entry points")
