# Contributing

Thanks for helping. This project makes PyTorch run on NVIDIA RTX 30-series GPUs in Intel Macs. Most changes touch
TinyDNN (the cuDNN implementation), the CUDA library replacements, the runtime patches or the build.

## Before you start

- **Bugs:** open an issue with the [bug report form](https://github.com/Hackoak/intel-mac-torch-gpu/issues/new?template=bug_report.yml).
  Include the wheel build, macOS version, GPU, intel-mac-cuda commit and a small script that shows the problem.
- **Features and larger changes:** open an issue first, so we can agree on the approach before you spend time on it.
- **Security problems:** follow [SECURITY.md](SECURITY.md). Please don't open a public issue.

## Development setup

Follow [BUILDING.md](native/source/full28/BUILDING.md). You need an Intel Mac with hardware virtualization, an RTX
30-series card on intel-mac-cuda, Python 3.12 and about 25 GB of free disk.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Keep each pull request to one change. Match the style of the code around it.
3. Add or update a verifier for what you changed: the `verify_*.py` scripts in `native/source/full28` (CUDA
   libraries and runtime) or in `native/source/full28/dnn` (TinyDNN). A verifier compares GPU results with a CPU
   reference and fails loudly.
4. Run the checks that cover your change. Before a release, the full pipeline must pass:

   ```sh
   cd native/source/full28/dnn
   ./clean_verify.sh   # ends with "Clean wheel and selected PyTorch tests verified"
   ```

5. Update the docs that describe the behaviour: the relevant checklist (`P2.6.md`, `P2.7.md`), `RELEASES.md` for a
   new known issue, and `CHANGELOG.md` under the next build.
6. Open the pull request and fill in the template.

## Guidelines

- **No build-machine data in commits or wheels.** No absolute paths to your home directory or volumes, user names,
  emails or serial numbers. `wheel_scrub.py` rejects a wheel that names a local path.
- **Don't add NVIDIA binaries or source.** NVIDIA headers are downloaded at build time, and `ptxas` runs in the
  compiler VM. See [NOTICE](native/source/full28/NOTICE).
- **Record limits honestly.** If something is only partly supported, say so in the checklist rather than leaving
  it out.

## Releases

Each build is a GitHub release tagged `pytorch-cuda-<build>`, with notes in `docs/releases/pytorch-cuda-<build>.md`.
A maintainer creates it as a draft with `native/source/full28/make_release.sh <build> <wheel>`, then reviews and
publishes it.

## Licence

By contributing, you agree that your contributions are licensed under the project's [BSD 3-Clause licence](LICENSE).
