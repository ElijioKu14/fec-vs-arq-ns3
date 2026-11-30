"""Analyse the realistic ns-3 runs (64-frame window, lossy ACKs) against the ideal cross-check.

    python realistic_ns3.py

Reads results/crosscheck.csv (ideal; also the FEC rows, which need no ACKs),
realistic.csv, sensitivity.csv and, when present, queue.csv (unpaced sender, finite queue).
Writes results/realistic_crossovers.csv, realistic_e4.csv, sensitivity_summary.csv,
queue_summary.csv, realistic_summary.txt and realistic_goodput_delay.png, sensitivity.png, queue.png.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "python_sim"))
sys.path.insert(0, str(HERE))
import plots  # noqa: E402
from compare_ns3 import p99_from_hist  # noqa: E402
from delay import LOSS_LIMIT  # noqa: E402

K = 1784
RES = HERE / "results"
RTTNAME = {1: "1ms", 50: "50ms", 600: "600ms"}


def pool(df, extra=()):
    rows = []
    df = df.copy()
    df["variant"] = df.method.replace({"HARQ": "M7d1"})
    keys = ["channel", "burst", "ber", "rtt_ms", "variant", *extra]
    for k, g in df.groupby(keys):
        d = dict(zip(keys, k))
        frames, correct = g.frames.sum(), g.correct.sum()
        loss = 1 - correct / frames
        hist = {}
        for h in g.delay_hist_us.fillna(""):
            for item in str(h).split(";"):
                if item:
                    a, b = item.split(":")
                    hist[int(a)] = hist.get(int(a), 0) + int(b)
        d.update(rtt=RTTNAME[int(d.pop("rtt_ms"))], depth=1, burst=int(d["burst"]), ber=float(d["ber"]),
                 goodput=g.win_correct.sum() * K / g.win_s.sum(), loss=loss,
                 delay_mean=(g.delay_mean_ms * g.correct).sum() / correct * 1e-3
                 if correct and loss <= LOSS_LIMIT else np.nan,
                 delay_p99=p99_from_hist(hist, frames) if loss <= LOSS_LIMIT else math.inf,
                 tx_per_frame=g.tx.sum() / frames, frames=int(frames),
                 queue_drops_per_frame=g.queue_drops.sum() / frames if "queue_drops" in g else 0.0)
        rows.append(d)
    return pd.DataFrame(rows)


def fmt(v):
    return f"{v:.2e}" if isinstance(v, float) and np.isfinite(v) else "none"


def main():
    ideal = pool(pd.read_csv(RES / "crosscheck.csv"))
    real_arq = pool(pd.read_csv(RES / "realistic.csv"))
    fec = ideal[ideal.variant.isin(["M1", "M2", "M3"])]
    real = pd.concat([fec, real_arq], ignore_index=True)

    # ---- crossovers, ideal vs realistic (same FEC rows, ARQ side changes)
    out = []
    for name, sel in (("random errors, fine grid", lambda t: t[(t.channel == "C1") & (t.variant != "M7d1")]),
                      ("16-bit bursts, no interleaving", lambda t: t[(t.channel == "C2") & (t.variant != "M7d1")])):
        a = plots.crossovers(sel(ideal))
        b = plots.crossovers(sel(real))
        j = a.merge(b, on=["channel", "burst", "rtt", "metric"], suffixes=("_ideal", "_realistic"))
        j["set"] = name
        out.append(j)
    cx = pd.concat(out, ignore_index=True)
    cx.to_csv(RES / "realistic_crossovers.csv", index=False)

    # ---- E4 realistic: Hybrid ARQ vs best FEC vs Selective Repeat, both with window 64 + lossy ACKs
    rows = []
    for (ch, L, p, rn), g in real.groupby(["channel", "burst", "ber", "rtt"]):
        f = g[g.variant.isin(["M1", "M2", "M3"])].sort_values("goodput").iloc[-1]
        h = g[g.variant == "M7d1"]
        sr = g[g.variant == "SR"]
        hi = ideal[(ideal.channel == ch) & (ideal.burst == L) & np.isclose(ideal.ber, p) & (ideal.rtt == rn)]
        if h.empty or sr.empty:
            continue
        h, sr = h.iloc[0], sr.iloc[0]
        sri = hi[hi.variant == "SR"]
        rows.append(dict(channel=ch, burst=L, ber=p, rtt=rn, fec=f.variant, fec_goodput=f.goodput, fec_loss=f.loss,
                         hybrid_goodput=h.goodput, hybrid_loss=h.loss, hybrid_delay_mean=h.delay_mean,
                         sr_goodput=sr.goodput, sr_loss=sr.loss, sr_delay_mean=sr.delay_mean,
                         sr_ideal_goodput=sri.goodput.iloc[0] if len(sri) else np.nan))
    e4 = pd.DataFrame(rows)
    e4.to_csv(RES / "realistic_e4.csv", index=False)

    # ---- sensitivity: Selective Repeat vs window and ACK loss
    sens = pool(pd.read_csv(RES / "sensitivity.csv"), extra=("window", "ack_loss"))
    sens.to_csv(RES / "sensitivity_summary.csv", index=False)

    # ---- text summary
    L = []
    L.append(f"Realistic ns-3 runs: window 64 for SR and Hybrid ARQ, ACKs through the same lossy channel "
             f"({int(real_arq.frames.sum()):,} frames); FEC rows from the cross-check (no ACKs).")
    L.append("")
    L.append("Crossover BER (best FEC beats best ARQ by > 1 %): ideal -> realistic")
    for _, r in cx.iterrows():
        nr = r.note_realistic if isinstance(r.note_realistic, str) else ""
        rv = "every BER" if nr.startswith("FEC better from the lowest") else fmt(r.crossover_ber_realistic)
        extra = f"  [{nr}]" if nr and not nr.startswith("FEC better from the lowest") else ""
        L.append(f"  {r['set']:<31} {r.rtt:>5} {r.metric:<10} {fmt(r.crossover_ber_ideal):>9} -> {rv:>9}{extra}")
    L.append("")
    L.append("Selective Repeat goodput on a clean link (BER 1e-6, random errors), Mbps: ideal -> window 64 + lossy ACKs")
    for rn in ("1ms", "50ms", "600ms"):
        a = ideal[(ideal.channel == "C1") & (ideal.variant == "SR") & (ideal.rtt == rn) & np.isclose(ideal.ber, 1e-6)]
        b = real[(real.channel == "C1") & (real.variant == "SR") & (real.rtt == rn) & np.isclose(real.ber, 1e-6)]
        c = real[(real.channel == "C1") & (real.variant == "M3") & (real.rtt == rn) & np.isclose(real.ber, 1e-6)]
        L.append(f"  RTT {rn:>5}: {a.goodput.iloc[0] / 1e6:5.2f} -> {b.goodput.iloc[0] / 1e6:5.2f}"
                 f"   (Reed-Solomon FEC {c.goodput.iloc[0] / 1e6:.2f})")
    L.append("")
    L.append("Hybrid ARQ (window 64, lossy ACKs) vs best FEC, random errors, RTT 50 ms: goodput Mbps / loss")
    for _, r in e4[(e4.channel == "C1") & (e4.rtt == "50ms") &
                   e4.ber.round(12).isin([1e-6, 1e-5, 1e-4, 1e-3, round(10 ** -2.5, 12), 1e-2])].iterrows():
        L.append(f"  BER {r.ber:.1e}: Hybrid {r.hybrid_goodput / 1e6:5.2f} / {r.hybrid_loss:.2g}   "
                 f"{r.fec} {r.fec_goodput / 1e6:5.2f} / {r.fec_loss:.2g}   SR {r.sr_goodput / 1e6:5.2f} / {r.sr_loss:.2g}")
    L.append("")
    L.append("Sensitivity, Selective Repeat goodput (Mbps), random errors: window x ACK loss (off/on)")
    for p in (1e-5, 1e-4, 1e-3):
        for rn in ("1ms", "50ms", "600ms"):
            parts = []
            for w in (8, 64, 1024, 0):
                v = [sens[(np.isclose(sens.ber, p)) & (sens.rtt == rn) & (sens.window == w) & (sens.ack_loss == a)]
                     .goodput.iloc[0] / 1e6 for a in (0, 1)]
                parts.append(f"W={'inf' if w == 0 else w}: {v[0]:.2f}/{v[1]:.2f}")
            L.append(f"  BER {p:.0e} RTT {rn:>5}  " + "   ".join(parts))
    # ---- finite queues: unpaced sender pushes its window into a device queue of Q packets
    qs = None
    if (RES / "queue.csv").exists():
        qs = pool(pd.read_csv(RES / "queue.csv"), extra=("window", "queue"))
        base = sens[sens.ack_loss == 1].copy()
        base["queue"] = 0
        qs = pd.concat([qs, base[base.window.isin([64, 1024])]], ignore_index=True)
        qs.to_csv(RES / "queue_summary.csv", index=False)
        L.append("")
        L.append("Finite queues, Selective Repeat with lossy ACKs: goodput Mbps / frame loss / mean delay ms "
                 "(queue 0 = paced sender, no queueing)")
        for p in (1e-5, 1e-4, 1e-3):
            for rn in ("1ms", "50ms", "600ms"):
                for w in (64, 1024):
                    parts = []
                    for q in (0, 16, 100, 1000):
                        r = qs[np.isclose(qs.ber, p) & (qs.rtt == rn) & (qs.window == w) & (qs.queue == q)]
                        if len(r):
                            r = r.iloc[0]
                            dm = f"{r.delay_mean * 1e3:.0f}" if np.isfinite(r.delay_mean) else "-"
                            parts.append(f"Q={q}: {r.goodput / 1e6:.2f}/{r.loss:.2g}/{dm}")
                    L.append(f"  BER {p:.0e} RTT {rn:>5} W={w:<4} " + "   ".join(parts))
    txt = "\n".join(L)
    (RES / "realistic_summary.txt").write_text(txt + "\n")
    print(txt)
    if qs is not None:
        fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
        qv = [0, 16, 100, 1000]
        x = np.arange(len(qv))
        for c, rn in enumerate(("1ms", "50ms", "600ms")):
            for row, w in enumerate((64, 1024)):
                ax = axs[row, c]
                for i, p in enumerate((1e-5, 1e-4, 1e-3)):
                    v = []
                    for q in qv:
                        r = qs[np.isclose(qs.ber, p) & (qs.rtt == rn) & (qs.window == w) & (qs.queue == q)]
                        v.append(r.goodput.iloc[0] / 1e6 if len(r) else np.nan)
                    ax.plot(x, v, marker="o", color=["#9cc3ee", "#2a78d6", "#0c447c"][i], label=f"BER {p:.0e}")
                ax.set_xticks(x, ["paced", "16", "100", "1000"])
                ax.set_title(f"SR goodput (Mbps), window {w}, RTT {rn}", loc="left")
                ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
                if row == 1:
                    ax.set_xlabel("device queue (packets)")
        axs[0, 0].legend(fontsize=8, frameon=False)
        fig.suptitle("ns-3: Selective Repeat with an unpaced sender and a finite queue (lossy ACKs)", x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(RES / "queue.png", dpi=150)

    # ---- figure 1: goodput and mean delay, random errors, per RTT
    col = {"M3": "#2a78d6", "SR": "#eb6834", "M7d1": "#008300", "SRi": "#eb6834"}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for c, rn in enumerate(("1ms", "50ms", "600ms")):
        sel = lambda t, v: t[(t.channel == "C1") & (t.variant == v) & (t.rtt == rn)].sort_values("ber")
        for row, met, scale in ((0, "goodput", 1e-6), (1, "delay_mean", 1e3)):
            ax = axs[row, c]
            a = sel(ideal, "SR")
            ax.plot(a.ber, a[met] * scale, color=col["SR"], ls="--", lw=1.5, label="Selective Repeat, ideal")
            b = sel(real, "SR")
            ax.plot(b.ber, b[met] * scale, color=col["SR"], lw=2.5, label="Selective Repeat, window 64 + lossy ACKs")
            h = sel(real, "M7d1")
            ax.plot(h.ber, h[met] * scale, color=col["M7d1"], lw=2, label="Hybrid ARQ, window 64 + lossy ACKs")
            f = sel(real, "M3")
            ax.plot(f.ber, f[met] * scale, color=col["M3"], lw=2, label="Reed-Solomon FEC")
            ax.set_xscale("log")
            if row == 1:
                ax.set_yscale("log"); ax.set_xlabel("channel BER")
            ax.set_title(f"{'Goodput (Mbps)' if row == 0 else 'Mean delay (ms)'}, RTT {rn}", loc="left")
            ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("ns-3 realistic runs, random errors: a 64-frame window caps ARQ on long links", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(RES / "realistic_goodput_delay.png", dpi=150)

    # ---- figure 2: sensitivity
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    ws = [8, 64, 1024, 0]
    x = np.arange(len(ws))
    for c, rn in enumerate(("1ms", "50ms", "600ms")):
        ax = axs[c]
        for i, p in enumerate((1e-5, 1e-4, 1e-3)):
            for a, ls in ((0, "-"), (1, "--")):
                v = [sens[(np.isclose(sens.ber, p)) & (sens.rtt == rn) & (sens.window == w) & (sens.ack_loss == a)]
                     .goodput.iloc[0] / 1e6 for w in ws]
                ax.plot(x, v, ls=ls, marker="o", color=["#9cc3ee", "#2a78d6", "#0c447c"][i],
                        label=f"BER {p:.0e}, ACK loss {'on' if a else 'off'}")
        ax.set_xticks(x, ["8", "64", "1024", "unlimited"]); ax.set_xlabel("window (frames)")
        ax.set_title(f"Selective Repeat goodput (Mbps), RTT {rn}", loc="left")
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(RES / "sensitivity.png", dpi=150)


if __name__ == "__main__":
    main()
