"""Tiny dependency-free ASCII spectrum plot for terminals and logs."""

from __future__ import annotations

import numpy as np


def ascii_spectrum(
    freqs: np.ndarray,
    amps: np.ndarray,
    fmax: float,
    markers: list[tuple[str, str, float]] | None = None,
    width: int = 64,
    height: int = 8,
    title: str = "",
) -> str:
    """Render a spectrum as bars from 0 to ``fmax`` Hz; markers are (symbol, name, freq) tuples."""
    m = (freqs > 0) & (freqs <= fmax)
    f, a = freqs[m], amps[m]
    if len(a) == 0:
        return "(empty spectrum)"
    cols = np.zeros(width)
    idx = np.minimum((f / fmax * width).astype(int), width - 1)
    np.maximum.at(cols, idx, a)
    top = cols.max() or 1.0
    levels = cols / top * height

    out = [title] if title else []
    for row in range(height, 0, -1):
        line = "".join("█" if lv >= row else ("▄" if lv >= row - 0.5 else " ") for lv in levels)
        out.append("│" + line)
    out.append("└" + "─" * width)
    if markers:
        mk = [" "] * width
        for sym, _name, freq in markers:
            c = int(freq / fmax * width)
            if 0 <= c < width:
                mk[c] = sym
        out.append(" " + "".join(mk))
        out.append(" " + "  ".join(f"{sym}={name} {freq:.1f} Hz" for sym, name, freq in markers))
    out.append(f" 0 Hz{' ' * (width - 12)}{fmax:.0f} Hz")
    return "\n".join(out)
