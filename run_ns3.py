"""ns-3 sweeps for E3/E4.

    python run_ns3.py [--set crosscheck|realistic|sensitivity|interleave|queue] [--budget SECONDS] [--jobs 2]

crosscheck (default): Python's ideal assumptions (unlimited window, ACKs never lost):

Runs the fecarq program (built by setup_ns3.sh) over
  * random errors (C1), the fine grid of 33 BERs, M1 M2 M3 SW SR, RTT 1/50/600 ms;
  * Hybrid ARQ on random errors, the 6 coarse BERs;
  * bursts L = 16 (C2), the 6 coarse BERs, M1 M2 M3 SW SR HARQ, no interleaving.
realistic: Selective Repeat and Hybrid ARQ with a 64-frame window, ACKs sent through the same
  lossy channel (FEC needs no ACKs: its cross-check rows apply unchanged); random errors on the
  fine grid and 16-bit bursts on the coarse grid, SW / SR / Hybrid ARQ, RTT 1/50/600 ms, 5 seeds.
sensitivity: Selective Repeat on random errors at BER 1e-5, 1e-4, 1e-3, window 8 / 64 / 1024 /
  unlimited x ACK loss off / on, RTT 1/50/600 ms, 3 seeds.
interleave: the E3 burst cases with interleaving, as in Python: FEC at the E3 depths (Hamming 64,
  BCH 64, RS 16) on bursts L = 4, 16, 64, plus SW / SR / Hybrid ARQ for L = 4 and 64 (L = 16 is in
  the cross-check), coarse BERs, RTT 1/50/600 ms, 5 seeds, ideal assumptions.
queue: Selective Repeat with an unpaced sender and a finite device queue of 16 / 100 / 1000 packets,
  window 64 / 1024, ACK loss on, random errors at BER 1e-5, 1e-4, 1e-3, RTT 1/50/600 ms, 3 seeds.
Results: results/<set>.csv (one row per run). Resumable; exit code 3 = budget used.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "python_sim"))
from run_experiment import BERS, FINE_BERS  # noqa: E402

# installed copy (bin, made by setup_ns3.sh) first, else the build tree
BIN = HERE / "bin" / "fecarq"
if not BIN.exists() or "NS3_DIR" in os.environ:
    BIN = Path(os.environ.get("NS3_DIR", Path.home() / "ns3build" / "ns-3.48")) / "build/scratch/fecarq/ns3.48-fecarq-optimized"
OUT = HERE / "results" / "crosscheck.csv"
WINDOW = 64
RTTS = [1, 50, 600]
CHUNK = 6


def tasks(nseeds, frames):
    t = []
    for p in FINE_BERS:
        for m in ("M1", "M2", "M3", "SW", "SR"):
            for r in RTTS:
                for s in range(nseeds):
                    t.append((m, "C1", p, 0, r, 0, 0, s, frames))
    for p in BERS:
        for r in RTTS:
            for s in range(nseeds):
                t.append(("HARQ", "C1", p, 0, r, 0, 0, s, frames))
                for m in ("M1", "M2", "M3", "SW", "SR", "HARQ"):
                    t.append((m, "C2", p, 16, r, 0, 0, s, frames))
    return t


def tasks_realistic(nseeds, frames):
    t = []
    for p in FINE_BERS:
        for m in ("SW", "SR", "HARQ"):
            for r in RTTS:
                for s in range(nseeds):
                    t.append((m, "C1", p, 0, r, WINDOW, 1, s, frames))
    for p in BERS:
        for m in ("SW", "SR", "HARQ"):
            for r in RTTS:
                for s in range(nseeds):
                    t.append((m, "C2", p, 16, r, WINDOW, 1, s, frames))
    return t


def tasks_sensitivity(nseeds, frames):
    t = []
    for p in (1e-5, 1e-4, 1e-3):
        for w in (8, 64, 1024, 0):
            for a in (0, 1):
                for r in RTTS:
                    for s in range(nseeds):
                        t.append(("SR", "C1", p, 0, r, w, a, s, frames))
    return t


E3_DEPTH = {"M1": 64, "M2": 64, "M3": 16}


def tasks_interleave(nseeds, frames):
    t = []
    for L in (4, 16, 64):
        for p in BERS:
            for r in RTTS:
                for s in range(nseeds):
                    for m in ("M1", "M2", "M3"):
                        t.append((m, "C2", p, L, r, 0, 0, s, frames, 0, E3_DEPTH[m]))
                    if L != 16:
                        for m in ("SW", "SR", "HARQ"):
                            t.append((m, "C2", p, L, r, 0, 0, s, frames, 0, 1))
    return t


def tasks_queue(nseeds, frames):
    t = []
    for p in (1e-5, 1e-4, 1e-3):
        for w in (64, 1024):
            for q in (16, 100, 1000):
                for r in RTTS:
                    for s in range(nseeds):
                        t.append(("SR", "C1", p, 0, r, w, 1, s, frames, q, 1))
    return t


def key(m, ch, p, L, r, w, a, s, q=0, d=1):
    w = 1 if m == "SW" else (0 if m in ("M1", "M2", "M3") else int(w))
    d = int(d) if m in ("M1", "M2", "M3") else 1
    return (m, ch, f"{float(p):.6g}", int(L), f"{float(r):g}", w, int(a), int(s), int(q or 0), d)


def main(argv):
    budget = float(argv[argv.index("--budget") + 1]) if "--budget" in argv else None
    jobs = int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else 2
    frames = int(argv[argv.index("--frames") + 1]) if "--frames" in argv else 100_000
    which = argv[argv.index("--set") + 1] if "--set" in argv else "crosscheck"
    nseeds = int(argv[argv.index("--seeds") + 1]) if "--seeds" in argv else (3 if which in ("sensitivity", "queue") else 5)
    global OUT
    OUT = HERE / "results" / f"{which}.csv"
    make = {"crosscheck": tasks, "realistic": tasks_realistic, "sensitivity": tasks_sensitivity,
            "interleave": tasks_interleave, "queue": tasks_queue}[which]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with open(OUT, newline="") as f:
            for r in csv.DictReader(f):
                done.add(key(r["method"], r["channel"], r["ber"], r["burst"], r["rtt_ms"], r["window"],
                             r["ack_loss"], r["seed"], r.get("queue") or 0, r.get("depth") or 1))
    todo = [t for t in make(nseeds, frames) if key(*t[:8], *(t[9:11] if len(t) > 9 else ())) not in done]
    # expensive runs (high BER, long RTT, Stop-and-Wait) spread across chunks
    todo.sort(key=lambda t: (t[2], t[4]))
    print(f"{len(done)} runs done, {len(todo)} to run", flush=True)
    if not todo:
        return 0
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp())
    chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
    running, nxt, finished = [], 0, 0
    while nxt < len(chunks) or running:
        while len(running) < jobs and nxt < len(chunks) and not (budget and time.time() - t0 > budget):
            tf = tmp / f"t{nxt}.csv"
            of = tmp / f"o{nxt}.csv"
            with open(tf, "w") as f:
                for t in chunks[nxt]:
                    f.write(",".join(str(x) for x in t) + "\n")
            running.append((subprocess.Popen([str(BIN), f"--tasks={tf}", f"--out={of}"]), of))
            nxt += 1
        for pr, of in list(running):
            if pr.poll() is not None:
                running.remove((pr, of))
                if pr.returncode != 0:
                    print(f"run failed (exit {pr.returncode})", flush=True)
                    return 1
                lines = of.read_text().splitlines()
                new = not OUT.exists()
                with open(OUT, "a") as f:
                    if new:
                        f.write(lines[0] + "\n")
                    for line in lines[1:]:
                        f.write(line + "\n")
                finished += 1
        if budget and time.time() - t0 > budget and nxt < len(chunks) and not running:
            print(f"budget used: {finished * CHUNK} runs this step, {len(todo) - finished * CHUNK} left", flush=True)
            return 3
        time.sleep(0.2)
    print(f"all runs done ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
