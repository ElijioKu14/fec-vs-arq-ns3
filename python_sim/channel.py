"""Channel models: C1 Binary Symmetric Channel and C2 Gilbert-Elliott burst channel.

Both generate *sparse* error positions for a continuous bit stream, so very low
BERs over billions of bits stay cheap. Calls are stateful: consecutive calls to
errors(n) describe consecutive stretches of one stream.

C2 definition (Phase 1 finding 1):
  Good state BER 0, Bad state BER h = 0.5.
  pi_bad = p / h,  r = P(Bad->Good) = 1/L,  q = P(Good->Bad) = r*pi_bad/(1-pi_bad).
  Mean burst length L = mean number of bits per visit to the Bad state.
"""
from __future__ import annotations

import numpy as np

H_BAD = 0.5


def point_seed(seed: int, channel: str, ber: float, burst: int = 0) -> list[int]:
    """Seed for one sweep point. Every method at a point gets the same stream (paired),
    and every (BER, burst, seed) gets its own independent stream."""
    return [int(seed), 1 if channel == "C1" else 2, int(round(ber * 1e12)), int(burst)]


class BSC:
    def __init__(self, p: float, rng: np.random.Generator):
        self.p = float(p)
        self.rng = rng
        self.next = int(rng.geometric(self.p)) - 1  # offset of the next error from the stream cursor

    def errors(self, n: int) -> np.ndarray:
        out = []
        pos = self.next
        while pos < n:
            m = int((n - pos) * self.p * 1.05) + 64
            gaps = self.rng.geometric(self.p, size=m).astype(np.int64)
            cs = pos + np.concatenate(([0], np.cumsum(gaps[:-1])))
            keep = cs[cs < n]
            out.append(keep)
            if len(keep) < m:
                pos = int(cs[len(keep)])
                break
            pos = int(cs[-1] + gaps[-1])
        self.next = pos - n
        return np.concatenate(out) if out else np.zeros(0, np.int64)


class GilbertElliott:
    def __init__(self, p: float, burst: float, rng: np.random.Generator):
        self.p, self.L, self.rng = float(p), float(burst), rng
        pi_bad = self.p / H_BAD
        self.r = 1.0 / self.L
        self.q = self.r * pi_bad / (1.0 - pi_bad)
        # start in the stationary distribution
        self.bad_bits = 0      # statistics for E0: bits spent in the Bad state
        self.bursts = 0        # number of Bad-state visits that started in the stream
        self.carry = False     # True when the next burst is the continuation of a cut one
        if rng.random() < pi_bad:
            self.start, self.length = 0, int(rng.geometric(self.r))
        else:
            self.start, self.length = int(rng.geometric(self.q)), int(rng.geometric(self.r))

    def errors(self, n: int) -> np.ndarray:
        """Error positions in the next n bits of the stream."""
        starts, lens = [], []
        s, ln = self.start, self.length
        while s < n:
            m = int((n - s) * self.q * 1.1) + 64
            g = self.rng.geometric(self.q, size=m).astype(np.int64)
            b = self.rng.geometric(self.r, size=m).astype(np.int64)
            b[0], g_first = ln, s
            # burst i starts at s_i; s_{i+1} = s_i + b_i + g_{i+1}
            st = np.empty(m, np.int64)
            st[0] = g_first
            st[1:] = g_first + np.cumsum(b[:-1] + g[1:])
            keep = st < n
            k = int(keep.sum())
            starts.append(st[:k]); lens.append(b[:k])
            if k < m:
                s, ln = int(st[k]), int(b[k])
                break
            s = int(st[-1] + b[-1] + self.rng.geometric(self.q))
            ln = int(self.rng.geometric(self.r))
        if starts:
            st = np.concatenate(starts); bl = np.concatenate(lens)
        else:
            st = bl = np.zeros(0, np.int64)
        self.bursts += len(st) - (1 if (self.carry and len(st)) else 0)
        self.carry = False
        # carry the part of the last burst that runs past n
        if len(st) and st[-1] + bl[-1] > n:
            over = int(st[-1] + bl[-1] - n)
            bl = bl.copy(); bl[-1] -= over
            self.start, self.length = 0, over
            self.carry = True
        else:
            self.start, self.length = s - n, ln
        tot = int(bl.sum())
        self.bad_bits += tot
        if tot == 0:
            return np.zeros(0, np.int64)
        base = np.repeat(st - np.concatenate(([0], np.cumsum(bl)[:-1])), bl)
        pos = base + np.arange(tot, dtype=np.int64)
        flip = self.rng.random(tot) < H_BAD
        return pos[flip]


def make_channel(channel: str, ber: float, burst: int, seed: int):
    rng = np.random.default_rng(point_seed(seed, channel, ber, burst))
    if channel == "C1":
        return BSC(ber, rng)
    return GilbertElliott(ber, burst, rng)
