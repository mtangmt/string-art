"""Write out everything needed to build the piece: preview, peg sequence, peg template."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .solver import Result, render


def sequence_text(result: Result, lines: int | None = None, per_row: int = 10) -> str:
    """Human-friendly stringing instructions, numbered in rows of ``per_row``."""
    lines = result.n_lines if lines is None else min(lines, result.n_lines)
    seq = result.sequence[: lines + 1]
    out = [
        f"# String art sequence - {result.board.shape}, {result.board.n_pegs} pegs, "
        f"{lines} lines, {result.thread_length_mm(lines) / 1000:.1f} m of thread",
        "# Peg 0 is at the top (circle) or top-left corner (square/rectangle); "
        "numbers increase clockwise.",
        f"# Start: tie off on peg {seq[0]}.",
        "",
    ]
    for i in range(1, len(seq), per_row):
        chunk = seq[i: i + per_row]
        out.append(f"{i:>5}: " + " ".join(f"{p:>3}" for p in chunk))
    return "\n".join(out) + "\n"


def peg_template_svg(result: Result, peg_diameter_mm: float = 1.5, label_every: int = 10) -> str:
    """True-scale SVG of the peg layout (mm units) - print at 100% or import into CAD."""
    board = result.board
    w, h = board.size_mm
    pad = 12.0
    pts = board.peg_positions_mm()
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w + 2 * pad}mm" height="{h + 2 * pad}mm" '
        f'viewBox="{-pad} {-pad} {w + 2 * pad} {h + 2 * pad}">',
        '<g fill="none" stroke="#999" stroke-width="0.2">',
        (f'<circle cx="{w / 2}" cy="{h / 2}" r="{w / 2}"/>' if board.shape == "circle"
         else f'<rect x="0" y="0" width="{w}" height="{h}"/>'),
        "</g>",
        '<g fill="black">',
    ]
    for x, y in pts:
        parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{peg_diameter_mm / 2}"/>')
    parts.append("</g>")
    parts.append('<g font-family="sans-serif" font-size="3" text-anchor="middle" '
                 'dominant-baseline="middle">')
    cx, cy = w / 2, h / 2
    for i in range(0, board.n_pegs, label_every):
        x, y = pts[i]
        d = np.array([x - cx, y - cy])
        d = d / (np.linalg.norm(d) or 1.0)
        parts.append(f'<text x="{x + d[0] * 6:.2f}" y="{y + d[1] * 6:.2f}">{i}</text>')
    parts.append("</g></svg>")
    return "\n".join(parts)


def export(result: Result, out_dir: str | Path, *, lines: int | None = None,
           thread_mm: float = 0.15, settings: dict | None = None,
           source_image: np.ndarray | None = None, photo: Image.Image | None = None) -> Path:
    """Write preview.png, sequence.txt, sequence.csv, pegs.svg and settings.json.

    ``photo`` (the original upload) is saved as photo.png so the export can be fully
    reloaded later with ``load_export``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = result.n_lines if lines is None else min(lines, result.n_lines)
    seq = result.sequence[: lines + 1]

    Image.fromarray(render(result, lines, long_side_px=2000, thread_mm=thread_mm)).save(out / "preview.png")
    if source_image is not None:
        Image.fromarray((np.clip(source_image, 0, 1) * 255).astype(np.uint8)).save(out / "processed.png")
    if photo is not None:
        photo.save(out / "photo.png")
    (out / "sequence.txt").write_text(sequence_text(result, lines))
    with open(out / "sequence.csv", "w") as f:
        f.write("step,from_peg,to_peg\n")
        for i in range(lines):
            f.write(f"{i + 1},{seq[i]},{seq[i + 1]}\n")
    (out / "pegs.svg").write_text(peg_template_svg(result))
    meta = {
        "board": {"shape": result.board.shape, "size_mm": result.board.size_mm,
                  "n_pegs": result.board.n_pegs,
                  "peg_spacing_mm": round(result.board.peg_spacing_mm(), 2)},
        "lines": lines,
        "thread_length_m": round(result.thread_length_mm(lines) / 1000, 2),
        "settings": settings or {},
    }
    (out / "settings.json").write_text(json.dumps(meta, indent=2, default=str))
    return out


def load_sequence(folder: str | Path) -> np.ndarray:
    """Peg sequence from an export's sequence.csv (len = lines + 1)."""
    rows = np.loadtxt(Path(folder) / "sequence.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    if len(rows) == 0:
        return np.zeros(1, dtype=np.int32)
    return np.concatenate([rows[:1, 1], rows[:, 2]]).astype(np.int32)


def list_exports(output_dir: str | Path) -> list[Path]:
    """Export folders under ``output_dir``, newest first."""
    root = Path(output_dir)
    if not root.exists():
        return []
    found = [d for d in root.iterdir() if (d / "settings.json").exists() and (d / "sequence.csv").exists()]
    return sorted(found, key=lambda d: d.stat().st_mtime, reverse=True)
