"""Check standing P2.6 commitments independently of the installed wheel."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMITMENTS = (
    "Intel macOS CUDA source build and isolation",
    "Runtime identity and vendor API compatibility",
    "Convolution workspace, scaling and allocation recovery",
    "FFT and Winograd convolution algorithms",
    "Mixed-layout convolution output and gradients",
    "Direct descriptors, data types and operator coverage",
    "Fused normalization and automatic Python module fusion",
    "Recurrent operations, packed sequences and projections",
    "Attention shapes, masks, dropout and nested training",
    "Backend operation graphs, execution plans and dynamic shapes",
    "CUDA graph capture, replay and allocation lifetimes",
    "Upstream test coverage and platform gates",
    "Installed wheel regression suite and real training",
)


def check(checklist, roadmap):
    rows = [
        line.strip("|").split("|")
        for line in checklist.splitlines()
        if line.startswith("| 26-")
    ]
    if len(rows) != len(COMMITMENTS):
        raise ValueError("P2.6 checklist has missing or extra commitments")
    outstanding = []
    for idx, (row, expected) in enumerate(zip(rows, COMMITMENTS)):
        key, title, state, evidence = map(str.strip, row)
        tag = "26-" + chr(ord("A") + idx)
        if (key, title) != (tag, expected):
            raise ValueError(f"Check the standing commitment for {tag}")
        if not evidence or state not in {"Verified", "Partial", "Open", "Blocked"}:
            raise ValueError(f"Missing evidence or invalid status for {tag}")
        if state != "Verified":
            outstanding.append(tag)
    (current,) = [line for line in roadmap.splitlines() if line.startswith("| P2.6 |")]
    (following,) = [
        line for line in roadmap.splitlines() if line.startswith("| P2.7 |")
    ]
    if "native/source/full28/dnn/P2.6.md" not in current:
        raise ValueError("Roadmap lost the P2.6 checklist link")
    if outstanding and ("On hold" not in following or "In progress" not in current):
        raise ValueError(f"Unresolved commitments still block P2.7 {outstanding}")
    return outstanding


if __name__ == "__main__":
    pending = check(
        (HERE / "P2.6.md").read_text(), (HERE.parents[3] / "ROADMAP.md").read_text()
    )
    print(
        f"{len(COMMITMENTS)} standing commitments checked. Remaining items {', '.join(pending) or 'none'}"
    )
