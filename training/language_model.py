"""Character tokenizer, PyTorch reference and inference for the TinyGPU transformer."""

import hashlib
import math
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent / "lm"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
B, T, D, H, L, FF, V, PAD = 32, 96, 128, 4, 3, 384, 65, 80
CONFIG = {
    "context": T,
    "width": D,
    "heads": H,
    "layers": L,
    "hidden": FF,
    "vocab": V,
    "padded": PAD,
}
SEED = 42
EPS = 1e-5


def encode(text, vocab):
    table = {ch: i for i, ch in enumerate(vocab)}
    unknown = set(text) - set(table)
    if unknown:
        raise ValueError(f"Unknown characters {sorted(unknown)!r}")
    return torch.tensor([table[c] for c in text], dtype=torch.long)


def corpus():
    path = ROOT / "data/input.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            f = Path(tmp) / "input.txt"
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "--max-time", "90", URL, "-o", f],
                check=True,
            )
            if hashlib.sha256(f.read_bytes()).hexdigest() != SHA:
                raise ValueError("Bad download")
            f.replace(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Bad corpus checksum")
    text = raw.decode()
    i, j = len(text) * 90 // 100, len(text) * 95 // 100
    vocab = "".join(sorted(set(text[:i])))
    if len(vocab) != V:
        raise ValueError("Unexpected alphabet")
    ids = encode(text, vocab)
    return vocab, ids[:i], ids[i:j], ids[j:]


def initial():
    rng = torch.Generator().manual_seed(SEED)

    def w(a, b, std=0.02):
        return torch.randn(a, b, generator=rng) * std

    s = {"token": w(PAD, D), "position": w(T, D, 0.008)}
    for i in range(L):
        for name in ("q", "k", "v"):
            s[f"{i}.{name}"] = w(D, D)
        s[f"{i}.o"] = w(D, D, 0.02 / math.sqrt(2 * L))
        s[f"{i}.up"] = w(D, FF)
        s[f"{i}.down"] = w(FF, D, 0.02 / math.sqrt(2 * L))
    s["head"] = w(D, PAD)
    return s


def forward(tokens, s):
    b, t = tokens.shape
    if t > T or t == 0:
        raise ValueError("Invalid sequence length")
    x = s["token"][tokens] + s["position"][:t]

    def rms(a):
        return a * torch.rsqrt(a.square().mean(-1, keepdim=True) + EPS)

    for i in range(L):
        h = rms(x)
        q, k, v = [
            (h @ s[f"{i}.{key}"]).view(b, t, H, D // H).transpose(1, 2)
            for key in ("q", "k", "v")
        ]
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + attended.transpose(1, 2).reshape(b, t, D) @ s[f"{i}.o"]
        x = x + F.silu(rms(x) @ s[f"{i}.up"]) @ s[f"{i}.down"]
    return (rms(x) @ s["head"])[..., :V]


def windows(ids):
    # Score each next character once, including the final partial window.
    for start in range(0, len(ids) - 1, B * T):
        n = min(B * T, len(ids) - start - 1)
        chunk = F.pad(ids[start : start + n + 1], (0, (-n) % T))
        yield chunk[:-1].view(-1, T), chunk[1:].view(-1, T), n


@torch.no_grad()
def metrics(ids, s):
    loss = correct = total = 0
    for x, y, n in windows(ids):
        z = forward(x, s).reshape(-1, V)[:n]
        target = y.reshape(-1)[:n]
        loss += float(F.cross_entropy(z, target, reduction="sum"))
        correct += int((z.argmax(1) == target).sum())
        total += n
    ce = loss / total
    return {
        "tokens": total,
        "ce": ce,
        "bpc": ce / math.log(2),
        "perplexity": math.exp(ce),
        "correct": correct,
    }


@torch.no_grad()
def generate(s, vocab, prompt, count=400, temperature=0.8, seed=SEED):
    if not prompt or count < 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid generation arguments")
    ids = encode(prompt, vocab)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(count):
        z = forward(ids[-T:][None, :], s)[0, -1] / temperature
        ids = torch.cat((ids, torch.multinomial(z.softmax(-1), 1, generator=rng)))
    return "".join(vocab[i] for i in ids.tolist())


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (
        obj["version"] != 1
        or obj["config"] != CONFIG
        or obj["sha256"] != SHA
        or len(set(obj["vocab"])) != V
        or len(obj["vocab"]) != V
    ):
        raise ValueError("Incompatible checkpoint")
    for k, t in initial().items():
        for prefix in ["w.", "m.", "v."]:
            a = obj["state"][prefix + k]
            if (
                a.shape != t.shape
                or a.dtype != torch.float32
                or not torch.isfinite(a).all()
            ):
                raise ValueError(k)
    return obj


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="ROMEO:\n")
    parser.add_argument("--length", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "best.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = load(args.checkpoint)
    state = {k[2:]: v for k, v in checkpoint["state"].items() if k.startswith("w.")}
    print(
        generate(
            state,
            checkpoint["vocab"],
            args.prompt,
            args.length,
            args.temperature,
            args.seed,
        )
    )
