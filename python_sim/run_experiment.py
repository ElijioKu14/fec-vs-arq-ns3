"""Parameter sweeps -> results CSV (one row per simulation run).

    python run_experiment.py e1        # E1: M0-M3 on random errors
    python run_experiment.py e2        # E2: bursts x interleaver depth
    python run_experiment.py e3        # E3 + E4: FEC vs ARQ vs Hybrid ARQ (coarse grid)
    python run_experiment.py e3fine    # E3 crossover grid: 8 BERs per decade
    python run_experiment.py refine    # extend points resting on few error events
    options: --jobs N (default 2), --seeds N (default 20), --quick (2 seeds, 1e5 frames),
             --budget SECONDS (stop after this long; exit code 3 = unfinished, rerun to resume)

Stop rule: each run continues until >= 100 frame errors or 10^6 frames.
Paired comparison: every method at a (channel, BER, burst, seed) point sees the same
channel bit stream. Sweeps resume: runs already in the CSV are skipped.
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")  # parallelism comes from --jobs

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from arq import CRC_FRAME_BITS, HYB, MAX_ATTEMPTS, count_attempts, crc_slots, hybrid_slots
from channel import make_channel
from codes import PAYLOAD_BITS, get_code
from fec_sim import fec_batch, frames_multiple

RESULTS_DIR = Path(__file__).resolve().parent.parent / "python_reference"   # copy of Python_fec/results (read-only reference)
BERS = [1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2]
FINE_BERS = [float(f"{10 ** (-6 + i / 8):.4g}") for i in range(33)]
BURSTS = [4, 16, 64]
DEPTHS = [1, 4, 16, 64]
E3_DEPTH = {"M1": 64, "M2": 64, "M3": 16}  # Phase 2 choice (e2_best_depth.csv)
SEEDS = 20
MIN_FRAME_ERRORS = 100
MAX_FRAMES = 10 ** 6
REFINE_FRAMES = 2 * 10 ** 7
MAX_ERRORS_PER_BATCH = 1_500_000

FEC_FIELDS = ["exp", "method", "channel", "ber", "burst", "depth", "seed", "frames", "frame_errors",
              "bit_errors", "detected_failures", "decoded_codewords", "channel_bits", "channel_errors",
              "residual_ber", "measured_ber", "seconds"]
ARQ_FIELDS = ["exp", "method", "channel", "ber", "burst", "depth", "seed", "frames", "slots", "wrong",
              "dropped"] + [f"n{i}" for i in range(1, MAX_ATTEMPTS + 1)] + [
              "channel_bits", "channel_errors", "measured_ber", "seconds"]
KEY = ("method", "channel", "ber", "burst", "depth", "seed")


# ------------------------------------------------------------------ single runs
def run_fec_point(method, channel, ber, burst=0, depth=1, seed=0,
                  min_frame_errors=MIN_FRAME_ERRORS, max_frames=MAX_FRAMES):
    t0 = time.time()
    code = get_code(method)
    ch = make_channel(channel, ber, burst, seed)
    mult = frames_multiple(code, depth)
    fb = code.frame_bits
    cap = max(mult, int(MAX_ERRORS_PER_BATCH / (ber * fb)) // mult * mult)
    F = max(mult, 2048 // mult * mult)
    frames = fe = be = det = dec = cherr = 0
    while frames < max_frames and fe < min_frame_errors:
        F = min(F, cap, -(-(max_frames - frames) // mult) * mult)
        pos = ch.errors(F * fb)
        fr, _, fail, nd = fec_batch(code, depth, pos, F)
        bad = np.zeros(F, bool); bad[fr] = True
        frames += F; fe += int((bad | fail).sum()); be += len(fr)
        det += int(fail.sum()); dec += nd; cherr += len(pos)
        F *= 4
    return dict(method=method, channel=channel, ber=ber, burst=burst, depth=depth, seed=seed,
                frames=frames, frame_errors=fe, bit_errors=be, detected_failures=det,
                decoded_codewords=dec, channel_bits=frames * fb, channel_errors=cherr,
                residual_ber=be / (frames * PAYLOAD_BITS), measured_ber=cherr / (frames * fb),
                seconds=round(time.time() - t0, 2))


def run_arq_point(method, channel, ber, burst=0, depth=1, seed=0,
                  min_frame_errors=MIN_FRAME_ERRORS, max_frames=MAX_FRAMES):
    """method 'M5M6' (CRC-32 ARQ; SW and SR share the slot outcomes) or 'M7' (Hybrid ARQ)."""
    t0 = time.time()
    ch = make_channel(channel, ber, burst, seed)
    slot_bits = CRC_FRAME_BITS if method == "M5M6" else HYB.frame_bits
    mult = 1 if method == "M5M6" else depth
    cap = max(mult, int(MAX_ERRORS_PER_BATCH / (ber * slot_bits)) // mult * mult)
    S = 4096
    hist = np.zeros(MAX_ATTEMPTS, np.int64)
    wrong = dropped = frames = slots = cherr = carry = 0
    while frames < max_frames and wrong + dropped < min_frame_errors:
        S = min(S, cap)
        pos = ch.errors(S * slot_bits)
        cherr += len(pos)
        if method == "M5M6":
            acc, wr = crc_slots(pos, S)
        else:
            acc, wr = hybrid_slots(pos, S, depth)
        n, st, new_carry = count_attempts(acc, wr, carry, MAX_ATTEMPTS)
        need = max_frames - frames
        if len(n) > need:  # stop exactly at max_frames
            n, st = n[:need], st[:need]
            used = int(n.sum()) - carry
            new_carry = 0
        else:
            used = S
        slots += used
        carry = new_carry
        frames += len(n)
        np.add.at(hist, n[st == 0] - 1, 1)
        wrong += int((st == 1).sum()); dropped += int((st == 2).sum())
        S *= 4
    row = dict(method=method, channel=channel, ber=ber, burst=burst, depth=depth, seed=seed,
               frames=frames, slots=slots, wrong=wrong, dropped=dropped,
               channel_bits=slots * slot_bits, channel_errors=cherr,
               measured_ber=cherr / max(1, slots * slot_bits), seconds=round(time.time() - t0, 2))
    row.update({f"n{i + 1}": int(hist[i]) for i in range(MAX_ATTEMPTS)})
    return row


# ------------------------------------------------------------------ sweeps
def tasks_e1(seeds):
    return [("e1", "fec", m, "C1", p, 0, 1, s) for p in BERS for s in seeds for m in ("M0", "M1", "M2", "M3")]


def tasks_e2(seeds):
    t = []
    for L in BURSTS:
        for p in BERS:
            for s in seeds:
                t.append(("e2", "fec", "M0", "C2", p, L, 1, s))
                for m in ("M1", "M2", "M3"):
                    for d in DEPTHS:
                        t.append(("e2", "fec", m, "C2", p, L, d, s))
    return t


def tasks_e3(seeds, bers, exp, with_hybrid=True):
    t = []
    for ch, L in [("C1", 0)] + [("C2", L) for L in BURSTS]:
        for p in bers:
            for s in seeds:
                for m in ("M1", "M2", "M3"):
                    t.append((exp, "fec", m, ch, p, L, 1 if ch == "C1" else E3_DEPTH[m], s))
                t.append((exp, "arq", "M5M6", ch, p, L, 1, s))
                if with_hybrid:
                    for d in ((1,) if ch == "C1" else (1, 16)):
                        t.append((exp, "arq", "M7", ch, p, L, d, s))
    return t


def _work(task):
    exp, kind, m, ch, p, L, d, s, kw = task
    f = run_fec_point if kind == "fec" else run_arq_point
    row = f(m, ch, p, L, d, s, **kw)
    row["exp"] = exp
    return kind, row


def _key(r):
    return (r["method"], r["channel"], f"{float(r['ber']):.6g}", int(r["burst"]), int(r["depth"]), int(r["seed"]))


def read_rows(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_sweep(tasks, outs: dict, jobs=2, kw=None, budget=None):
    """tasks: (exp, kind, method, channel, ber, burst, depth, seed); outs: kind -> csv path."""
    kw = kw or {}
    done = set()
    writers, files = {}, {}
    for kind, path in outs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        done |= {(kind,) + _key(r) for r in read_rows(path)}
        new = not path.exists() or path.stat().st_size == 0
        files[kind] = open(path, "a", newline="")
        writers[kind] = csv.DictWriter(files[kind], FEC_FIELDS if kind == "fec" else ARQ_FIELDS)
        if new:
            writers[kind].writeheader()
    todo = [t + (kw,) for t in tasks
            if (t[1],) + _key(dict(method=t[2], channel=t[3], ber=t[4], burst=t[5], depth=t[6], seed=t[7])) not in done]
    print(f"{len(tasks)} runs, {len(tasks) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        for f in files.values():
            f.close()
        return True
    t0 = time.time()
    finished = True
    with Pool(jobs) as pool:
        for i, (kind, row) in enumerate(pool.imap_unordered(_work, todo, chunksize=1), 1):
            writers[kind].writerow(row); files[kind].flush()
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} runs, {time.time() - t0:.0f} s", flush=True)
            if budget and time.time() - t0 > budget and i < len(todo):
                print(f"  time budget reached after {i}/{len(todo)} runs; rerun to resume", flush=True)
                finished = False
                pool.terminate()
                break
    for f in files.values():
        f.close()
    return finished


REFINE_SEGMENTS = REFINE_FRAMES // MAX_FRAMES  # 20 segments of 10^6 frames = 2x10^7 frames per seed


def refine_tasks():
    """Points whose pooled estimate rests on 1-99 error events (or a 95 % CI wider than
    +-50 %) although every seed ran the full 10^6 frames are extended to 2x10^7 frames
    per seed. The extension is run as 19 further 10^6-frame segments per seed on
    independent streams (seed + 1000*j); plots.py adds them to their seed's row.
    Cheapest points (lowest BER) first."""
    import pandas as pd
    from stats import pooled
    R = RESULTS_DIR
    tasks, seen = [], set()
    for exp, kind, path in (("e1", "fec", R / "e1.csv"), ("e2", "fec", R / "e2.csv"),
                            ("e3", "fec", R / "e3_fec.csv"), ("e3", "arq", R / "e3_arq.csv")):
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for k, g in df.groupby(["method", "channel", "ber", "burst", "depth"]):
            capped = bool((g.frames >= MAX_FRAMES).all())
            if kind == "fec":
                ev = int(g.frame_errors.sum())
                st = pooled(g.residual_ber.values, g.bit_errors.sum(), (g.frames * PAYLOAD_BITS).sum())
                wide = ev > 0 and st["ci"] > 0.5 * st["value"]
            else:
                ev = int((g.wrong + g.dropped).sum())
                wide = False
            pt = (kind,) + tuple(k)
            if capped and (0 < ev < MIN_FRAME_ERRORS or wide) and pt not in seen:
                seen.add(pt)
                for sd in sorted(g.seed.unique()):
                    for j in range(1, REFINE_SEGMENTS):
                        tasks.append((exp, kind, k[0], k[1], float(k[2]), int(k[3]), int(k[4]), int(sd) + 1000 * j))
    tasks.sort(key=lambda t: (t[4], t[7] // 1000))
    return tasks


def main(argv):
    jobs = int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else 2
    nseeds = int(argv[argv.index("--seeds") + 1]) if "--seeds" in argv else SEEDS
    kw = {}
    if "--quick" in argv:
        nseeds, kw = 2, dict(max_frames=10 ** 5)
    budget = float(argv[argv.index("--budget") + 1]) if "--budget" in argv else None
    seeds = list(range(nseeds))
    R = RESULTS_DIR
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "e1":
        return run_sweep(tasks_e1(seeds), {"fec": R / "e1.csv"}, jobs, kw, budget)
    elif cmd == "e2":
        return run_sweep(tasks_e2(seeds), {"fec": R / "e2.csv"}, jobs, kw, budget)
    elif cmd == "e3":
        return run_sweep(tasks_e3(seeds, BERS, "e3"), {"fec": R / "e3_fec.csv", "arq": R / "e3_arq.csv"},
                         jobs, kw, budget)
    elif cmd == "e3fine":
        return run_sweep(tasks_e3(seeds, FINE_BERS, "e3fine", with_hybrid=False),
                         {"fec": R / "e3fine_fec.csv", "arq": R / "e3fine_arq.csv"}, jobs, kw, budget)
    elif cmd == "refine":
        t = refine_tasks()
        print(f"refine: {len({x[1:7] for x in t})} points", flush=True)
        return run_sweep(t, {"fec": R / "refined_fec.csv", "arq": R / "refined_arq.csv"}, jobs, kw, budget)
    elif cmd == "time":
        for m in ("M0", "M1", "M2", "M3"):
            for p in (1e-6, 1e-3, 1e-2):
                r = run_fec_point(m, "C1", p)
                print(m, p, r["frames"], r["frame_errors"], r["seconds"], "s", flush=True)
    else:
        print(__doc__)


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv) in (True, None) else 3)
