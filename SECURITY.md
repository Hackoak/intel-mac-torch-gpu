# Security policy

## Supported versions

| Build | Supported |
|---|---|
| Latest release (28) | Yes |
| Earlier builds (8–27) | No. Their wheels are not distributed. |

## Reporting a vulnerability

Please report security problems privately, through GitHub:
**[Report a vulnerability](https://github.com/Hackoak/intel-mac-torch-gpu/security/advisories/new)**.
Don't open a public issue.

Include what you found, how to reproduce it, and the build and macOS version you used. If the report is confirmed,
the fix ships in a new build and the advisory is published with it.

## Scope

In scope: this repository's code and patches, and the wheels published in its releases. Problems in PyTorch itself,
in intel-mac-cuda or in NVIDIA's tools belong with those projects, but tell us too if this build makes them worse.

CUDA IPC lets processes of the same user share GPU memory through the firmware server, as CUDA does. The firmware
server's socket is the trust boundary.
