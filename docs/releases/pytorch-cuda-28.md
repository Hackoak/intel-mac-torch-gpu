# Build 28 · First public wheel

<sub>Released 25 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 28 is build 27's code, rebuilt so that the wheel contains nothing specific to the machine it was built on. It is the first build published with a download.

> [!TIP]
> **Install:** download the wheel and its `.sha256` below, then run
> `shasum -a 256 -c *.whl.sha256 && pip install torch-*.whl` in a Python 3.12 environment.

## Highlights

- **Download and install.** A single wheel for Python 3.12 on Intel macOS, checked with SHA-256.
- **No build-machine paths.** Every one of the wheel's 11,319 files was scanned; none names a local directory.
- **Portable runtime libraries.** The CUDA library replacements link the system libc++ and find their tools through `CUDA_HOME` or `PATH`.

## What's new

### Packaging

- Sources compile with `-ffile-prefix-map`; PyTorch's build-configuration text is rewritten to that prefix.
- Debug maps and machine-specific rpaths are stripped from every library.
- `wheel_scrub.py` checks the finished wheel and stops the build if any file still names a local path.

### Runtime

- NVRTC and the driver API find Clang and ptxas through `TINYJIT_CLANG`/`TINYJIT_PTXAS`, `$CUDA_HOME/bin` or `PATH`.
- Default firmware directory: `/usr/local/share/tinygpu-fw/firmware`.

## Known issues

- Runtime compilation (TorchScript's GPU fuser, `torch.cuda.jiterator`, NVRTC) needs the toolkit Clang and the compiler VM; see [BUILDING.md](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-28/native/source/full28/BUILDING.md).
- Accepted limits are listed in [P2.7.md](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-28/native/source/full28/P2.7.md).

## Verification

- Full pipeline: 98 upstream tests, 0 failures; CIFAR-10 93.46% with 10,000/10,000 agreement.
- The verification log matches build 27's apart from timings.

## Assets

| File | SHA-256 |
|---|---|
| `torch-2.8.0a0+gitba56102-28tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` | `ba113406e321d596ec975c2a4b8d6228e783daab1bd76df2147b1091c34c446d` |
| `torch-2.8.0a0+gitba56102-28tinydnn-cp312-cp312-macosx_26_0_x86_64.whl.sha256` | checksum file |

## Requirements

- Intel Mac with an NVIDIA RTX 30-series card (GA10x, sm_86), driven by [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda) and its firmware server (`/tmp/tinygpu-fw.sock`).
- Python 3.12. Without the firmware server, `import torch` works and `torch.cuda.is_available()` is `False`.
- CUDA IPC needs the firmware server built with [vram-ipc.patch](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-28/native/source/full28/patches/fw-server/vram-ipc.patch).

## Documentation

- [Build guide](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-28/native/source/full28/BUILDING.md)
- [Release notes and checksums](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-28/native/source/full28/RELEASES.md)
- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-28/native/source/full28/P2.7.md)

---

[← Build 27](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-27) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-28/CHANGELOG.md)
