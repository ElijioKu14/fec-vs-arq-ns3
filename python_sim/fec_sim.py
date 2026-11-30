"""Fast, exact FEC simulation engine (+ reference full pipeline for E0).

fec_batch() takes the channel's sparse error positions for a batch of F frames and
returns which payload bits are still wrong after decoding. It
  1. maps each error back through the de-interleaver to (codeword, bit);
  2. skips codewords with no errors and codewords with <= t symbol errors
     (always corrected; proven in E0);
  3. decodes only codewords with > t symbol errors, from the error pattern alone
     (all codes are linear, so the payload does not change the outcome);
     for Reed-Solomon these are counted as detected failures directly
     (miscorrection probability < 5e-14, see codes.ReedSolomon).
E0 'fastpath' checks it against full_batch(): real encode -> interleave -> channel
-> de-interleave -> decode with random payloads.
"""
from __future__ import annotations

import numpy as np

from codes import PAYLOAD_BITS, Code, NoCode, ReedSolomon
from interleaver import deinterleave, interleave, map_positions

K = PAYLOAD_BITS


def frames_multiple(code: Code, depth: int) -> int:
    """Batch sizes (in frames) must hold a whole number of interleaver groups."""
    from math import gcd
    return depth // gcd(code.cpf, depth)


def fec_batch(code: Code, depth: int, pos: np.ndarray, F: int, exact: bool = False):
    """Returns (res_frame, res_bit, fail, n_decoded):
    res_frame/res_bit -- frame index and payload-bit index of every residual error;
    fail             -- (F,) bool, decoder reported failure in some codeword of the frame;
    n_decoded        -- number of codewords with > t symbol errors."""
    fail = np.zeros(F, bool)
    empty = np.zeros(0, np.int64)
    if len(pos) == 0:
        return empty, empty, fail, 0
    n, unit, cpf, kb = code.n, code.unit, code.cpf, code.k_bits
    cw, b = map_positions(np.asarray(pos, np.int64), n, unit, depth)
    order = np.lexsort((b, cw))
    cw, b = cw[order], b[order]
    if isinstance(code, NoCode):
        return cw, b, fail, int(len(np.unique(cw)))
    key = np.unique(cw * n + b // unit)          # distinct (codeword, symbol) pairs
    ucw, nsym = np.unique(key // n, return_counts=True)
    bad = ucw[nsym > code.t]
    if len(bad) == 0:
        return empty, empty, fail, 0
    sel = np.isin(cw, bad)
    cwb, bb = cw[sel], b[sel]
    if isinstance(code, ReedSolomon) and not exact:
        fail[np.unique(bad // cpf)] = True
        keep = bb < kb
        fr, lc, j = cwb[keep] // cpf, cwb[keep] % cpf, bb[keep]
    else:
        row = np.searchsorted(bad, cwb)
        e = np.zeros((len(bad), code.n_bits), np.uint8)
        e[row, bb] = 1
        if exact:
            res, f = code.decode_blocks(e)
        else:
            res, f = code.decode_errors(e)
        fail[np.unique(bad[f] // cpf)] = True
        r, j = np.nonzero(res)
        fr, lc = bad[r] // cpf, bad[r] % cpf
    pb = lc * kb + j
    keep = pb < K
    return fr[keep].astype(np.int64), pb[keep].astype(np.int64), fail, int(len(bad))


def full_batch(code: Code, depth: int, pos: np.ndarray, F: int, rng: np.random.Generator):
    """Reference path: real payloads through the real encoder and decoder."""
    payload = rng.integers(0, 2, size=(F, K), dtype=np.uint8)
    stream = interleave(code.encode(payload), code.unit, depth)
    stream[np.asarray(pos, np.int64)] ^= 1
    out, f = code.decode(deinterleave(stream, code.n, code.unit, depth))
    fr, pb = np.nonzero(out != payload)
    fail = np.zeros(F, bool)
    fail[np.unique(np.nonzero(f)[0] // code.cpf)] = True
    return fr.astype(np.int64), pb.astype(np.int64), fail
