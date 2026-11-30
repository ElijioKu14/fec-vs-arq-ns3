"""Block interleaver over a stream of codewords (cross-frame, Phase 2 decision).

Codewords are taken in groups of `depth`. Inside a group, symbol j of codeword i
is sent at symbol slot j*depth + i (column-wise read-out). A symbol is `unit`
bits (1 for Hamming/BCH, 8 for Reed-Solomon, so RS bytes stay intact).
depth 1 = no interleaving.
"""
from __future__ import annotations

import numpy as np


def interleave(cw: np.ndarray, unit: int, depth: int) -> np.ndarray:
    """cw: (C, n*unit) bits, C a multiple of depth -> 1-D transmitted bit stream."""
    C, nb = cw.shape
    n = nb // unit
    assert C % depth == 0, "number of codewords must be a multiple of the depth"
    x = cw.reshape(C // depth, depth, n, unit).transpose(0, 2, 1, 3)
    return x.reshape(-1)


def deinterleave(stream: np.ndarray, n: int, unit: int, depth: int) -> np.ndarray:
    """Inverse of interleave(): 1-D stream -> (C, n*unit)."""
    x = stream.reshape(-1, n, depth, unit).transpose(0, 2, 1, 3)
    return x.reshape(-1, n * unit)


def map_positions(pos: np.ndarray, n: int, unit: int, depth: int):
    """Transmitted bit positions -> (global codeword index, bit index inside the codeword)."""
    s, u = np.divmod(pos, unit)
    g, w = np.divmod(s, depth * n)
    j, i = np.divmod(w, depth)
    return g * depth + i, j * unit + u


def latency(depth: int, codeword_time: float) -> float:
    """Mean receiver buffering latency of the interleaver: (1.5*d - 1) codeword times (0 if off)."""
    return 0.0 if depth <= 1 else (1.5 * depth - 1) * codeword_time
