"""E5 (stretch): unequal error protection for 32-bit floats.

51 float32 values ~ N(0,1) per frame (1,632 bits), random errors (C1). Each scheme
splits the 32 bits of every float into segments; a segment's bits from all 51
floats are concatenated (float-major) and protected by one code. Metric: numeric
error, not only BER.
  catastrophic float: relative error > 100 % or not finite (sign / exponent hits)
  mean absolute error: each float's |error| clipped at 10 (non-finite -> 10)

    python e5.py [--jobs 2] [--seeds 20] [--budget SECONDS]
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import csv
import sys
import time
from multiprocessing import Pool

import numpy as np

from channel import BSC, point_seed
from codes import BCH6351, Hamming74, NoCode
from run_experiment import MAX_FRAMES, MIN_FRAME_ERRORS, RESULTS_DIR, _key, read_rows

NF = 51          # floats per frame
FB = 32          # bits per float (bit 0 = sign, 1-8 exponent, 9-31 mantissa)
BERS = [1e-5, 1e-4, 1e-3, 3e-3, 1e-2]
SE, MANT = list(range(9)), list(range(9, 32))
SCHEMES = {
    "none":     [("M0", list(range(32)))],
    "bch_se":   [("M2", SE), ("M0", MANT)],
    "bch_all":  [("M2", list(range(32)))],
    "uep_9_23": [("M2", SE), ("M1", MANT)],
    "uep_8_24": [("M2", list(range(8))), ("M1", list(range(8, 32)))],
    "ham_all":  [("M1", list(range(32)))],
}
LABELS = {
    "none": "No protection",
    "bch_se": "BCH on sign + exponent, mantissa unprotected",
    "bch_all": "BCH on all 32 bits",
    "uep_9_23": "UEP: BCH sign + exponent (9), Hamming mantissa (23)",
    "uep_8_24": "UEP: BCH top 8, Hamming low 24 (plan's split)",
    "ham_all": "Hamming on all 32 bits",
}
_CODES = {"M0": NoCode, "M1": Hamming74, "M2": BCH6351}
FIELDS = ["method", "channel", "ber", "burst", "depth", "seed", "frames", "frame_errors", "floats",
          "bit_errors", "catastrophic", "abs_err_sum", "overhead", "seconds"]


class Segment:
    def __init__(self, method, bits):
        self.code = _CODES[method]()
        self.bits = np.array(bits)
        self.msg_bits = NF * len(bits)
        if method == "M0":
            self.k = self.n = self.msg_bits
            self.cpf, self.t = 1, 0
        else:
            self.k, self.n, self.t = self.code.k, self.code.n, self.code.t
            self.cpf = -(-self.msg_bits // self.k)
        self.frame_bits = self.cpf * self.n


def layout(scheme):
    segs = [Segment(m, b) for m, b in SCHEMES[scheme]]
    off = np.cumsum([0] + [s.frame_bits for s in segs])
    return segs, off, int(off[-1])


def overhead(scheme):
    return layout(scheme)[2] / (NF * FB) - 1


def damage_fast(scheme, pos, F):
    """Error positions in F frames -> (F, 51) uint32 XOR masks of the decoded floats."""
    segs, off, fbits = layout(scheme)
    mask = np.zeros((F, NF), np.uint32)
    fr, inf = np.divmod(np.asarray(pos, np.int64), fbits)
    for s, o in zip(segs, off[:-1]):
        sel = (inf >= o) & (inf < o + s.frame_bits)
        f, b = fr[sel], inf[sel] - o
        if len(f) == 0:
            continue
        cw = f * s.cpf + b // s.n
        cb = b % s.n
        if s.t == 0:
            rf, ridx = f, (cw % s.cpf) * s.k + cb
        else:
            ucw, cnt = np.unique(cw, return_counts=True)
            bad = ucw[cnt > s.t]
            if len(bad) == 0:
                continue
            keep = np.isin(cw, bad)
            e = np.zeros((len(bad), s.n), np.uint8)
            e[np.searchsorted(bad, cw[keep]), cb[keep]] = 1
            res, _ = s.code.decode_errors(e)
            r, j = np.nonzero(res)
            rf, ridx = bad[r] // s.cpf, (bad[r] % s.cpf) * s.k + j
        ok = ridx < s.msg_bits
        rf, ridx = rf[ok], ridx[ok]
        fl, bi = np.divmod(ridx, len(s.bits))
        np.bitwise_xor.at(mask, (rf, fl), (np.uint32(1) << (31 - s.bits[bi]).astype(np.uint32)))
    return mask


def damage_full(scheme, pos, F, rng):
    """Reference: real floats through the real encoders and decoders."""
    segs, off, fbits = layout(scheme)
    vals = rng.standard_normal((F, NF)).astype(np.float32)
    u = vals.view(np.uint32)
    allbits = ((u[:, :, None] >> np.arange(31, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)  # F x 51 x 32
    tx = []
    for s in segs:
        msg = np.zeros((F, s.cpf * s.k), np.uint8)
        msg[:, :s.msg_bits] = allbits[:, :, s.bits].reshape(F, -1)
        cw = s.code.encode_blocks(msg.reshape(F * s.cpf, s.k)) if s.t else msg
        tx.append(cw.reshape(F, -1))
    stream = np.hstack(tx).reshape(-1)
    stream[np.asarray(pos, np.int64)] ^= 1
    rx = stream.reshape(F, fbits)
    outbits = allbits.copy()
    for s, o in zip(segs, off[:-1]):
        blk = rx[:, o:o + s.frame_bits].reshape(F * s.cpf, s.n)
        msg = s.code.decode_blocks(blk)[0] if s.t else blk
        outbits[:, :, s.bits] = msg.reshape(F, -1)[:, :s.msg_bits].reshape(F, NF, len(s.bits))
    w = (np.uint32(1) << np.arange(31, -1, -1, dtype=np.uint32))
    out = (outbits.astype(np.uint32) * w).sum(axis=2, dtype=np.uint32)
    return out ^ u


def float_errors(mask: np.ndarray, rng: np.random.Generator):
    """Numeric damage of the floats whose bits were flipped (values drawn ~ N(0,1))."""
    m = mask[mask != 0]
    if len(m) == 0:
        return 0, 0.0
    x = rng.standard_normal(len(m)).astype(np.float32)
    y = (x.view(np.uint32) ^ m).view(np.float32)
    with np.errstate(all="ignore"):
        err = np.abs(y.astype(np.float64) - x.astype(np.float64))
        fin = np.isfinite(err)
        cat = (~fin) | (err > np.abs(x.astype(np.float64)))
        clipped = np.where(fin, np.minimum(err, 10.0), 10.0)
    return int(cat.sum()), float(clipped.sum())


def run_e5_point(scheme, ber, seed, min_frame_errors=MIN_FRAME_ERRORS, max_frames=MAX_FRAMES):
    t0 = time.time()
    _, _, fbits = layout(scheme)
    ch = BSC(ber, np.random.default_rng(point_seed(seed, "C1", ber, 500)))
    vrng = np.random.default_rng([seed, 99, int(round(ber * 1e12))])
    frames = fe = be = cat = 0
    abs_sum = 0.0
    F = 2048
    cap = max(64, int(1_500_000 / (ber * fbits)))
    while frames < max_frames and fe < min_frame_errors:
        F = min(F, cap, max_frames - frames)
        mask = damage_fast(scheme, BSC.errors(ch, F * fbits), F)
        fe += int((mask != 0).any(axis=1).sum())
        be += int(np.unpackbits(mask.view(np.uint8)).sum())
        c, a = float_errors(mask, vrng)
        cat += c; abs_sum += a; frames += F
        F *= 4
    return dict(method=scheme, channel="C1", ber=ber, burst=0, depth=1, seed=seed, frames=frames,
                frame_errors=fe, floats=frames * NF, bit_errors=be, catastrophic=cat,
                abs_err_sum=abs_sum, overhead=round(overhead(scheme), 4), seconds=round(time.time() - t0, 2))


def _work(t):
    return run_e5_point(*t)


def main(argv):
    jobs = int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else 2
    nseeds = int(argv[argv.index("--seeds") + 1]) if "--seeds" in argv else 20
    budget = float(argv[argv.index("--budget") + 1]) if "--budget" in argv else None
    out = RESULTS_DIR / "e5.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {_key(r) for r in read_rows(out)}
    tasks = [(sc, p, s) for p in BERS for s in range(nseeds) for sc in SCHEMES
             if (sc, "C1", f"{p:.6g}", 0, 1, s) not in done]
    new = not out.exists() or out.stat().st_size == 0
    print(f"E5: {len(tasks)} runs to do", flush=True)
    if not tasks:
        return True
    t0 = time.time()
    with open(out, "a", newline="") as f, Pool(jobs) as pool:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(_work, tasks), 1):
            w.writerow(row); f.flush()
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} runs, {time.time() - t0:.0f} s", flush=True)
            if budget and time.time() - t0 > budget and i < len(tasks):
                print(f"  time budget reached after {i}/{len(tasks)} runs; rerun to resume", flush=True)
                pool.terminate()
                return False
    return True


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv) else 3)
