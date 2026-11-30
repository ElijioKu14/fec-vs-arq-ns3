"""Error-correcting codes M0-M3 (+ RS(255,227) for M7 Hybrid ARQ).

Every code is systematic: the k message symbols come first, parity after.
Bits inside a symbol are MSB first. One frame carries the 223-byte (1,784-bit)
payload, split into `cpf` codewords; the last one is zero-padded if needed.

Two decoding paths:
  encode()/decode()  -- the real coder (galois for BCH and Reed-Solomon), used by E0
                        and by the reference full pipeline;
  decode_errors()    -- fast path used by the simulator: decodes an *error pattern*
                        alone (all codes are linear, so the payload does not change
                        the outcome). Only called for codewords with > t symbol errors.
"""
from __future__ import annotations

from functools import cached_property
from itertools import combinations

import numpy as np

PAYLOAD_BYTES = 223
PAYLOAD_BITS = 8 * PAYLOAD_BYTES  # 1,784


def _bits_to_int(bits: np.ndarray) -> np.ndarray:
    """(m, n) 0/1 array -> (m,) uint64, column 0 is the most significant bit."""
    n = bits.shape[1]
    w = (np.uint64(1) << np.arange(n - 1, -1, -1, dtype=np.uint64))
    return (bits.astype(np.uint64) * w).sum(axis=1, dtype=np.uint64)


def _int_to_bits(x: np.ndarray, n: int) -> np.ndarray:
    sh = np.arange(n - 1, -1, -1, dtype=np.uint64)
    return ((x[:, None] >> sh) & np.uint64(1)).astype(np.uint8)


class Code:
    method = ""
    label = ""
    n = k = t = 0
    unit = 1  # bits per symbol

    @property
    def n_bits(self):
        return self.n * self.unit

    @property
    def k_bits(self):
        return self.k * self.unit

    @property
    def cpf(self):  # codewords per frame
        return -(-PAYLOAD_BITS // self.k_bits)

    @property
    def frame_bits(self):
        return self.cpf * self.n_bits

    @property
    def overhead(self):
        return self.frame_bits / PAYLOAD_BITS - 1

    # payload <-> message blocks
    def split(self, payload: np.ndarray) -> np.ndarray:
        F = payload.shape[0]
        m = np.zeros((F, self.cpf * self.k_bits), np.uint8)
        m[:, :PAYLOAD_BITS] = payload
        return m.reshape(F * self.cpf, self.k_bits)

    def join(self, msgs: np.ndarray) -> np.ndarray:
        return msgs.reshape(-1, self.cpf * self.k_bits)[:, :PAYLOAD_BITS]

    def encode(self, payload):
        return self.encode_blocks(self.split(payload))

    def decode(self, cw):
        """cw: (F*cpf, n_bits) -> (payload (F, K), per-codeword failure flag)."""
        msgs, fail = self.decode_blocks(cw)
        return self.join(msgs), fail


class NoCode(Code):
    method, label = "M0", "No protection"
    n = k = PAYLOAD_BITS
    t = 0

    def encode_blocks(self, m):
        return m.copy()

    def decode_blocks(self, c):
        return c.copy(), np.zeros(len(c), bool)

    def decode_errors(self, e):
        return e.copy(), np.zeros(len(e), bool)


class Hamming74(Code):
    method, label = "M1", "Hamming (7,4)"
    n, k, t = 7, 4, 1
    # codeword = d0 d1 d2 d3 p0 p1 p2
    P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], np.uint8)

    @cached_property
    def H(self):
        return np.hstack([self.P.T, np.eye(3, dtype=np.uint8)])  # 3 x 7

    @cached_property
    def table(self):
        """error pattern (7-bit int, bit 6 = position 0) -> residual pattern after decoding."""
        cols = _bits_to_int(self.H.T)  # syndrome of a single error at each position
        pats = np.arange(128, dtype=np.uint64)
        bits = _int_to_bits(pats, 7)
        syn = _bits_to_int((bits @ self.H.T) % 2)
        res = pats.copy()
        for j in range(7):
            hit = syn == cols[j]
            res[hit] ^= np.uint64(1) << np.uint64(6 - j)
        return res

    def encode_blocks(self, m):
        return np.hstack([m, (m @ self.P) % 2]).astype(np.uint8)

    def decode_blocks(self, c):
        syn = _bits_to_int((c @ self.H.T) % 2)
        cols = _bits_to_int(self.H.T)
        out = c.copy()
        for j in range(7):
            out[syn == cols[j], j] ^= 1
        return out[:, :4], np.zeros(len(c), bool)  # Hamming cannot tell that it failed

    def decode_errors(self, e):
        r = self.table[_bits_to_int(e).astype(np.int64)]
        return _int_to_bits(r, 7)[:, :4], np.zeros(len(e), bool)


class BCH6351(Code):
    method, label = "M2", "BCH (63,51)"
    n, k, t = 63, 51, 2

    @cached_property
    def bch(self):
        import galois
        return galois.BCH(63, 51)

    @cached_property
    def _syn_cols(self):
        G = np.array(self.bch.G, dtype=np.uint8)  # [I | P]
        Pm = G[:, self.k:]
        H = np.hstack([Pm.T, np.eye(self.n - self.k, dtype=np.uint8)])  # 12 x 63
        return _bits_to_int(H.T)  # syndrome (12-bit) of a single error at each position

    @cached_property
    def _table(self):
        """syndrome -> correction pattern (bounded-distance decoding, weight <= t); -1 = no entry."""
        cols = self._syn_cols
        corr = np.full(1 << 12, -1, np.int64)
        corr[0] = 0
        for w in range(1, self.t + 1):
            for pos in combinations(range(self.n), w):
                s = 0
                pat = 0
                for j in pos:
                    s ^= int(cols[j]); pat |= 1 << (62 - j)
                corr[s] = pat
        return corr

    def syndromes(self, e_int):
        out = np.zeros(len(e_int), np.uint64)
        for j in range(self.n):
            bit = (e_int >> np.uint64(62 - j)) & np.uint64(1)
            out ^= bit * self._syn_cols[j]
        return out

    def encode_blocks(self, m):
        import galois
        GF2 = galois.GF(2)
        return np.array(self.bch.encode(GF2(m)), dtype=np.uint8)

    def decode_blocks(self, c):
        import galois
        GF2 = galois.GF(2)
        msg, nerr = self.bch.decode(GF2(c), errors=True)
        return np.array(msg, dtype=np.uint8), np.asarray(nerr) < 0

    def decode_errors(self, e):
        ei = _bits_to_int(e)
        corr = self._table[self.syndromes(ei).astype(np.int64)]
        fail = corr < 0
        res = ei.copy()
        res[~fail] ^= corr[~fail].astype(np.uint64)
        return _int_to_bits(res, 63)[:, :self.k], fail


class ReedSolomon(Code):
    unit = 8
    n = 255

    @cached_property
    def rs(self):
        import galois
        return galois.ReedSolomon(self.n, self.k)

    def encode_blocks(self, m):
        sym = np.packbits(m, axis=1)
        cw = np.array(self.rs.encode(self.rs.field(sym)), dtype=np.uint8)
        return np.unpackbits(cw, axis=1)

    def decode_blocks(self, c):
        sym = np.packbits(c, axis=1)
        msg, nerr = self.rs.decode(self.rs.field(sym), errors=True)
        return np.unpackbits(np.array(msg, dtype=np.uint8), axis=1), np.asarray(nerr) < 0

    def decode_errors(self, e):
        # Beyond t symbol errors a bounded-distance RS decoder either reports failure or
        # miscorrects; miscorrection probability < 1/t! (< 5e-14 for t = 16; McEliece &
        # Swanson 1986) and E0 sees none. Counted as a detected failure: the decoder
        # returns the received message bytes unchanged.
        return e[:, :self.k_bits].copy(), np.ones(len(e), bool)


class RS255223(ReedSolomon):
    method, label = "M3", "Reed-Solomon (255,223)"
    k, t = 223, 16


class RS255227(ReedSolomon):
    """M7 Hybrid ARQ: 223 payload bytes + 4 CRC-32 bytes inside one RS codeword (t = 14)."""
    method, label = "M7", "Hybrid ARQ: RS(255,227) + CRC-32"
    k, t = 227, 14


CODES = {"M0": NoCode, "M1": Hamming74, "M2": BCH6351, "M3": RS255223}


def get_code(method: str) -> Code:
    return CODES[method]()
