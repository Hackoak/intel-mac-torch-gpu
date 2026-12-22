import torch, os
torch.manual_seed(0)
fails = 0
def chk(name, g, r, tol):
    global fails
    e = (g.detach().float().cpu() - r.detach().float()).abs().max().item(); m = r.detach().abs().max().item()
    ok = e <= tol * max(1.0, m); fails += not ok
    print(("PASS" if ok else "FAIL"), name, f"rel err {e/max(1.0,m):.1e}")
print("TORCH_BLAS_PREFER_CUBLASLT =", os.environ.get("TORCH_BLAS_PREFER_CUBLASLT"), "| DISABLE_ADDMM_CUDA_LT =", os.environ.get("DISABLE_ADDMM_CUDA_LT"))
for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 3e-2), (torch.float64, 1e-12)):
    n = str(dt).split('.')[1]
    lin = torch.nn.Linear(37, 23).to(dt); lc = torch.nn.Linear(37, 23).double(); lc.load_state_dict(lin.state_dict())
    x = torch.randn(51, 37, dtype=dt); xc = x.clone().double().requires_grad_(); xg = x.clone().cuda().requires_grad_()
    lin = lin.cuda(); yg = lin(xg); yc = lc(xc)
    chk(f"{n} Linear fwd", yg, yc, tol)
    yg.sum().backward(); yc.sum().backward()
    chk(f"{n} Linear dW", lin.weight.grad, lc.weight.grad, tol)
    chk(f"{n} Linear db", lin.bias.grad, lc.bias.grad, tol)
    chk(f"{n} Linear dx", xg.grad, xc.grad, tol)
a, b, c = torch.randn(29, 41, device="cuda"), torch.randn(41, 17, device="cuda"), torch.randn(17, device="cuda")
ref = c.double().cpu() + a.double().cpu() @ b.double().cpu()
chk("_addmm_activation relu", torch._addmm_activation(c, a, b), torch.relu(ref), 1e-5)
chk("_addmm_activation gelu(tanh)", torch._addmm_activation(c, a, b, use_gelu=True), torch.nn.functional.gelu(ref, approximate='tanh'), 1e-5)
x = torch.randn(64, 48, device="cuda"); y = torch.randn(48, 80, device="cuda")
chk("mm", x @ y, x.double().cpu() @ y.double().cpu(), 1e-5)
chk("bmm", torch.bmm(x.view(4, 16, 48), y.view(1, 48, 80).expand(4, 48, 80).contiguous()),
    torch.bmm(x.double().cpu().view(4, 16, 48), y.double().cpu().view(1, 48, 80).expand(4, 48, 80).contiguous()), 1e-5)
print("ALL PASS" if not fails else f"{fails} FAILED")
