"""Full-size TinyDNN launches with independent, chunked FP32 CPU references."""

import gc
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def check(b, h, kheads, vheads, m, n, d, w, masked=False, causal=False):
    dtype = torch.float16 if masked else torch.bfloat16
    case = {
        "batch": b,
        "heads": [h, kheads, vheads],
        "lengths": [m, n],
        "widths": [d, w],
        "masked": masked,
        "causal": causal,
    }
    print("Starting", case, flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gen = torch.randn if masked else torch.rand
    inputs = [
        gen(b, heads, length, width, device="cuda", dtype=dtype, requires_grad=True)
        for heads, length, width in [(h, m, d), (kheads, n, d), (vheads, n, w)]
    ]
    mask = (
        torch.randint(0, 2, (b, 1, m, n), dtype=torch.bool, device="cuda")
        if masked
        else None
    )
    with (
        sdpa_kernel(SDPBackend.CUDNN_ATTENTION),
        torch.autograd.profiler.profile(use_kineto=False) as profile,
    ):
        y = F.scaled_dot_product_attention(
            *inputs,
            attn_mask=mask,
            is_causal=causal,
            enable_gqa=h != kheads or h != vheads,
        )
        grad = torch.ones_like(y) if masked else torch.randn_like(y)
        y.backward(grad)
        torch.cuda.synchronize()
    names = {e.name for e in profile.function_events}
    for suffix in ("", "_backward"):
        assert "aten::_scaled_dot_product_cudnn_attention" + suffix in names
    case["peak_bytes"] = torch.cuda.max_memory_allocated()
    print("Native forward and backward completed", case["peak_bytes"], flush=True)
    errors = [0.0] * 4
    for i in range(b):
        refs = [t[i : i + 1].detach().float().cpu().requires_grad_() for t in inputs]
        q, k, v = refs
        with sdpa_kernel(SDPBackend.MATH):
            value = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(h // kheads, 1),
                v.repeat_interleave(h // vheads, 1),
                attn_mask=mask[i : i + 1].cpu() if masked else None,
                is_causal=causal,
            )
        value.backward(grad[i : i + 1].float().cpu())
        for j, (actual, ref) in enumerate(
            zip(
                [y, *[t.grad for t in inputs]],
                [value, *[t.grad for t in refs]],
                strict=True,
            )
        ):
            a = actual[i : i + 1].detach().cpu().float()
            r = ref.detach()
            errors[j] = max(errors[j], (a - r).abs().max().item())
            if masked:
                atol, rtol = 0.003, 0.002
            elif not j:
                atol, rtol = 0.001, 0.01
            else:
                atol, rtol = 0.005, 0.03
            torch.testing.assert_close(a, r, atol=atol, rtol=rtol)
        del value, refs, q, k, v
    case["max_abs_error_output_dq_dk_dv"] = errors
    print("Passed", errors, flush=True)
    return case


if __name__ == "__main__":
    torch.manual_seed(1316)
    torch.set_num_threads(2)
    root = Path(torch.__file__).resolve().parents[5]
    assert torch._C._cudnn.implementation == "TinyDNN"
    lib = Path(torch.__file__).parent / "lib/libtorch_cuda.dylib"
    with lib.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    cases = []
    for args in [
        (2, 32, 32, 32, 157, 6404, 128, 128, True),
        (4, 32, 8, 4, 512, 1024, 128, 128, False, True),
        (32, 16, 16, 16, 640, 640, 128, 64),
        (32, 16, 16, 16, 640, 640, 256, 64),
    ]:
        cases.append(check(*args))
        gc.collect()
    (root / "full-attention.json").write_text(
        json.dumps(
            {
                "torch_cuda_sha256": digest,
                "torch": torch.__version__,
                "seed": 1316,
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )
