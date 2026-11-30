"""CRC-32 and retransmission protocols (M5 Stop-and-Wait, M6 Selective Repeat, M7 Hybrid ARQ).

Retransmission runs on a stream of transmission *slots* cut from the channel stream:
a frame uses consecutive slots until one is accepted or MAX_ATTEMPTS have failed
(then it is dropped). Stop-and-Wait and Selective Repeat see the same slot outcomes;
they differ only in timing (delay.py).

CRC detection is computed exactly from the error pattern: CRC-32 is affine, so
crc(m ^ e) = crc(m) ^ crc_lin(e) and an error pattern is undetected iff the XOR of
the per-bit syndromes over its positions is 0, whatever the payload.
"""
from __future__ import annotations

import zlib

import numpy as np
from numba import njit

from codes import PAYLOAD_BITS, PAYLOAD_BYTES, RS255227
from interleaver import map_positions

CRC_BITS = 32
CRC_FRAME_BITS = PAYLOAD_BITS + CRC_BITS  # 1,816
MAX_ATTEMPTS = 8


# ------------------------------------------------------------------ CRC-32 on bit arrays
def _crc_bits(payload: np.ndarray) -> np.ndarray:
    by = np.packbits(payload, axis=1)
    vals = np.array([zlib.crc32(r.tobytes()) for r in by], dtype=np.uint32)
    return ((vals[:, None] >> np.arange(31, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)


def attach_crc(payload: np.ndarray) -> np.ndarray:
    return np.hstack([payload, _crc_bits(payload)])


def check_crc(frames: np.ndarray) -> np.ndarray:
    return (_crc_bits(frames[:, :-CRC_BITS]) == frames[:, -CRC_BITS:]).all(axis=1)


def strip_crc(frames: np.ndarray) -> np.ndarray:
    return frames[:, :-CRC_BITS]


def _make_syndromes(nbytes: int) -> np.ndarray:
    """Per-bit CRC syndrome for a frame of nbytes payload bytes + 32 CRC bits."""
    zero = zlib.crc32(bytes(nbytes))
    nb = 8 * nbytes
    syn = np.zeros(nb + 32, np.uint32)
    buf = bytearray(nbytes)
    for i in range(nb):
        buf[i // 8] = 0x80 >> (i % 8)
        syn[i] = zlib.crc32(bytes(buf)) ^ zero
        buf[i // 8] = 0
    syn[nb:] = (np.uint32(1) << np.arange(31, -1, -1, dtype=np.uint32))
    return syn


SYNDROME = _make_syndromes(PAYLOAD_BYTES)


def crc_residual(err_bits: np.ndarray) -> np.ndarray:
    """XOR of the syndromes of a set of error positions inside one CRC frame (0 = undetected)."""
    return np.bitwise_xor.reduce(SYNDROME[err_bits]) if len(err_bits) else np.uint32(0)


# ------------------------------------------------------------------ slot outcomes
def crc_slots(pos: np.ndarray, S: int):
    """S slots of CRC frames (1,816 bits each). Returns (accepted, wrong):
    accepted = no error or an undetected error; wrong = accepted with errors."""
    acc = np.ones(S, bool)
    wrong = np.zeros(S, bool)
    if len(pos):
        slot, bit = np.divmod(np.asarray(pos, np.int64), CRC_FRAME_BITS)
        starts = np.flatnonzero(np.r_[True, slot[1:] != slot[:-1]])
        us = slot[starts]
        syn = np.bitwise_xor.reduceat(SYNDROME[bit], starts)
        acc[us] = syn == 0
        wrong[us] = syn == 0
    return acc, wrong


HYB = RS255227()


def hybrid_slots(pos: np.ndarray, S: int, depth: int):
    """S slots of RS(255,227) codewords (CRC inside). A slot is accepted when the RS
    decoder succeeds (<= 14 byte errors); otherwise the decoder flags failure and the
    frame is resent. (Miscorrections, < 1e-11, would also be caught by the CRC.)"""
    acc = np.ones(S, bool)
    if len(pos):
        cw, b = map_positions(np.asarray(pos, np.int64), HYB.n, HYB.unit, depth)
        key = np.unique(cw * HYB.n + b // 8)
        ucw, nsym = np.unique(key // HYB.n, return_counts=True)
        acc[ucw[nsym > HYB.t]] = False
    return acc, np.zeros(S, bool)


# ------------------------------------------------------------------ attempt counter
@njit(cache=True)
def count_attempts(acc, wrong, carry, max_attempts):
    """Walk the slot outcomes. Returns (attempts per finished frame, status per frame
    [0 correct, 1 delivered wrong, 2 dropped], attempts already spent on the unfinished frame)."""
    n = len(acc)
    out_n = np.empty(n, np.int64)
    out_s = np.empty(n, np.int64)
    nf = 0
    a = carry
    for i in range(n):
        a += 1
        if acc[i]:
            out_n[nf] = a
            out_s[nf] = 1 if wrong[i] else 0
            nf += 1
            a = 0
        elif a == max_attempts:
            out_n[nf] = a
            out_s[nf] = 2
            nf += 1
            a = 0
    return out_n[:nf], out_s[:nf], a


def count_attempts_naive(acc, wrong, max_attempts=MAX_ATTEMPTS):
    """Plain frame-by-frame loop, used by E0 to check count_attempts()."""
    res, i = [], 0
    while True:
        for a in range(1, max_attempts + 1):
            if i >= len(acc):
                return res
            ok, w = acc[i], wrong[i]
            i += 1
            if ok:
                res.append((a, 1 if w else 0)); break
        else:
            res.append((max_attempts, 2))
