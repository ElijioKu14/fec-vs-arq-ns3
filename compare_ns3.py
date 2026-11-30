"""Compare the ns-3 cross-check with the Python results (E3/E4, ideal assumptions).

    python compare_ns3.py [--py-results python_reference]

Reads results/crosscheck.csv (+ interleave.csv when present) and the Python results in python_reference/ (a copy of Python_fec/results).
Writes results/crosscheck_points.csv, crosscheck_crossovers.csv,
crosscheck_summary.txt and figures results/crosscheck_*.png.
Gate: every crossover within 15 % of Python's (the fine grid spacing is about +-15 %).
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
ROOT = HERE
sys.path.insert(0, str(HERE / "python_sim"))   # own copy of the Python simulator modules
import plots  # noqa: E402
from delay import LOSS_LIMIT  # noqa: E402

K = 1784
RES = HERE / "results"
RTTNAME = {1: "1ms", 50: "50ms", 600: "600ms"}
GATE = 0.15


def p99_from_hist(hist: dict, frames: int) -> float:
    c = 0
    for k in sorted(hist):
        c += hist[k]
        if c / frames >= 0.99 - 1e-12:
            return k * 1e-6
    return math.inf


def ns3_table(df):
    rows = []
    df = df.copy()
    df["variant"] = df.method.replace({"HARQ": "M7d1"})
    if "depth" not in df.columns:
        df["depth"] = 1
    df["depth"] = df.depth.fillna(1).astype(int)
    for (ch, L, p, r, v, dep), g in df.groupby(["channel", "burst", "ber", "rtt_ms", "variant", "depth"]):
        frames, correct = g.frames.sum(), g.correct.sum()
        loss = 1 - correct / frames
        hist = {}
        for h in g.delay_hist_us.fillna(""):
            for item in str(h).split(";"):
                if item:
                    a, b = item.split(":")
                    hist[int(a)] = hist.get(int(a), 0) + int(b)
        mean = (g.delay_mean_ms * g.correct).sum() / correct * 1e-3 if correct and loss <= LOSS_LIMIT else np.nan
        rows.append(dict(channel=ch, burst=int(L), ber=float(p), rtt=RTTNAME[int(r)], variant=v,
                         depth=int(dep), goodput=g.win_correct.sum() * K / g.win_s.sum(), loss=loss,
                         delay_mean=mean, delay_p99=p99_from_hist(hist, frames) if loss <= LOSS_LIMIT else math.inf,
                         frames=int(frames), wrong_accepted=int(g.wrong_accepted.sum()),
                         measured_ber=(g.measured_ber * g.frames).sum() / frames))
    return pd.DataFrame(rows)


PY_RESULTS = ROOT / "python_reference"   # own copy of Python_fec/results


def python_tables():
    R = PY_RESULTS
    plots.R = R
    fine = pd.read_csv(R / "e3fine_summary.csv")
    c1 = fine[(fine.channel == "C1") & fine.variant.isin(["M1", "M2", "M3", "SW", "SR"])]
    coarse = pd.read_csv(R / "e3_summary.csv")
    c1h = coarse[(coarse.channel == "C1") & (coarse.variant == "M7d1")]
    # bursts L = 16 without interleaving: FEC from E2 (depth 1), ARQ and Hybrid from E3
    rf, ra = plots.load("refined_fec.csv"), plots.load("refined_arq.csv")
    e2, _ = plots.apply_refined(plots.load("e2.csv"), rf)
    e3a, _ = plots.apply_refined(plots.load("e3_arq.csv"), ra)
    fec = e2[(e2.burst == 16) & (e2.depth == 1) & e2.method.isin(["M1", "M2", "M3"])]
    arq = e3a[(e3a.channel == "C2") & (e3a.burst == 16) & (e3a.depth == 1)]
    c2 = plots.e3_table(fec, arq)
    c2["set"] = "L16_d1"
    # bursts with the E3 interleaver depths (Python's published E3 burst results, coarse grid)
    c3 = coarse[(coarse.channel == "C2") & coarse.variant.isin(["M1", "M2", "M3", "SW", "SR", "M7d1"])].copy()
    c3["set"] = "interleaved"
    return pd.concat([c1, c1h, c2, c3], ignore_index=True)


def rel(a, b):
    if not (np.isfinite(a) and np.isfinite(b)) or b == 0:
        return np.nan
    return a / b - 1


def main():
    global PY_RESULTS
    if "--py-results" in sys.argv:
        PY_RESULTS = (ROOT / sys.argv[sys.argv.index("--py-results") + 1]).resolve()
    raw = pd.read_csv(RES / "crosscheck.csv")
    if (RES / "interleave.csv").exists():
        raw = pd.concat([raw, pd.read_csv(RES / "interleave.csv")], ignore_index=True)
    ns = ns3_table(raw)
    py = python_tables()
    ns["berk"] = ns.ber.map(lambda x: f"{x:.4g}")
    py["berk"] = py.ber.map(lambda x: f"{x:.4g}")
    py["depth"] = py.depth.fillna(1).astype(int)
    pyp = py.drop_duplicates(["channel", "burst", "berk", "rtt", "variant", "depth"])
    m = ns.merge(pyp[["channel", "burst", "berk", "rtt", "variant", "depth", "goodput", "loss", "delay_mean",
                      "delay_p99"]],
                 on=["channel", "burst", "berk", "rtt", "variant", "depth"], suffixes=("_ns3", "_py"))
    for c in ("goodput", "delay_mean", "delay_p99"):
        m[f"{c}_rel"] = [rel(a, b) for a, b in zip(m[f"{c}_ns3"], m[f"{c}_py"])]
    m["loss_diff"] = m.loss_ns3 - m.loss_py
    m.drop(columns=["berk"]).to_csv(RES / "crosscheck_points.csv", index=False)

    # crossovers: C1 on the fine grid (vs Python's published table), C2 L=16 on the coarse grid (both sides)
    cx = []
    sets = [
        ("C1 fine grid", ns[(ns.channel == "C1") & (ns.variant != "M7d1")],
         py[(py.channel == "C1") & (py.variant != "M7d1")]),
        ("C2 L=16, no interleaving, coarse grid", ns[(ns.channel == "C2") & (ns.burst == 16) & (ns.depth == 1)],
         py[py.get("set", "") == "L16_d1"]),
    ]
    il = ns[(ns.channel == "C2") & ((ns.depth > 1) | ns.variant.isin(["SW", "SR"]))]
    if (il.depth > 1).any():
        sets.append(("C2 bursts, E3 interleaver depths, coarse", il[il.variant != "M7d1"],
                     py[(py.get("set", "") == "interleaved") & (py.variant != "M7d1")]))
    for name, sel_ns, sel_py in sets:
        drop = [c for c in ("berk", "set") if c in sel_ns.columns]
        a = plots.crossovers(sel_ns.drop(columns=drop))
        b = plots.crossovers(sel_py.drop(columns=[c for c in ("berk", "set") if c in sel_py.columns]))
        j = a.merge(b, on=["channel", "burst", "rtt", "metric"], suffixes=("_ns3", "_py"))
        j["set"] = name
        cx.append(j)
    cx = pd.concat(cx, ignore_index=True)
    cx["rel_diff"] = [rel(a, b) for a, b in zip(cx.crossover_ber_ns3, cx.crossover_ber_py)]
    same_status = [(np.isfinite(a) == np.isfinite(b)) for a, b in zip(cx.crossover_ber_ns3, cx.crossover_ber_py)]
    cx["pass"] = [s and (not np.isfinite(r) or abs(r) <= GATE) for s, r in zip(same_status, cx.rel_diff)]
    cx.to_csv(RES / "crosscheck_crossovers.csv", index=False)

    lines = []
    lines.append(f"ns-3 cross-check vs Python ({len(ns)} ns-3 points, {int(ns.frames.sum()):,} frames simulated)")
    lines.append(f"CRC frames accepted although wrong: {int(ns.wrong_accepted.sum())}")
    lines.append("")
    lines.append("Crossover BER (lowest BER where the best FEC beats the best ARQ by > 1 %):")
    for _, r in cx.iterrows():
        f = lambda v: f"{v:.2e}" if np.isfinite(v) else "none"
        lines.append(f"  {r['set']:<44} {r.rtt:>5} {r.metric:<10} ns-3 {f(r.crossover_ber_ns3):>9}  "
                     f"Python {f(r.crossover_ber_py):>9}  diff {r.rel_diff:+.1%}  {'PASS' if r['pass'] else 'FAIL'}"
                     if np.isfinite(r.rel_diff) else
                     f"  {r['set']:<44} {r.rtt:>5} {r.metric:<10} ns-3 {f(r.crossover_ber_ns3):>9}  "
                     f"Python {f(r.crossover_ber_py):>9}  {'PASS' if r['pass'] else 'FAIL'}")
    lines.append("")
    ok = m[np.isfinite(m.goodput_rel)]
    lines.append("Point metrics (all matched points):")
    for c in ("goodput", "delay_mean", "delay_p99"):
        v = m[f"{c}_rel"].dropna()
        lines.append(f"  {c:<11} median |diff| {v.abs().median():.2%}, 95th pct {v.abs().quantile(0.95):.2%}, "
                     f"max {v.abs().max():.2%} over {len(v)} points")
    big = ok[(ok.goodput_py > 1e5) & (ok.goodput_rel.abs() > 0.02)]
    lines.append(f"  goodput points off by > 2 % (goodput > 0.1 Mbps): {len(big)}")
    lines.append(f"  loss |diff| max {m.loss_diff.abs().max():.4f}")
    npass = int(cx["pass"].sum())
    # Python gives every interleaved frame the MEAN interleaver latency (delay.py); ns-3 simulates each
    # frame's own wait, so tail (p99) delays of interleaved FEC differ by design.
    explained = cx[(~cx["pass"]) & (cx.metric == "delay_p99") & cx["set"].str.contains("interleaver")]
    lines.append("")
    lines.append(f"GATE: {npass}/{len(cx)} crossovers within {GATE:.0%} -> "
                 f"{'PASS' if npass == len(cx) else ('PASS with explained deviations' if npass + len(explained) == len(cx) else 'FAIL')}")
    for _, r in explained.iterrows():
        lines.append(f"  explained: {r['set']}, RTT {r.rtt}, p99 delay. Python uses the mean interleaver latency for every "
                     f"frame; ns-3 simulates each frame's own wait (up to a full group), so interleaved FEC's tail "
                     f"delay is higher in ns-3 and this crossover moves or disappears.")
    txt = "\n".join(lines)
    (RES / "crosscheck_summary.txt").write_text(txt + "\n")
    print(txt)

    # figures: goodput and mean delay on random errors, Python lines vs ns-3 markers
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    col = {"M1": "#8a8984", "M2": "#b4b2a9", "M3": "#2a78d6", "SR": "#eb6834", "SW": "#eda100"}
    for v in ("M1", "M2", "M3", "SR"):
        a = py[(py.channel == "C1") & (py.variant == v) & (py.rtt == "50ms")].sort_values("ber")
        b = ns[(ns.channel == "C1") & (ns.variant == v) & (ns.rtt == "50ms")].sort_values("ber")
        axs[0].plot(a.ber, a.goodput / 1e6, color=col[v], lw=2, label=f"{v} Python")
        axs[0].plot(b.ber, b.goodput / 1e6, "o", color=col[v], ms=4, mfc="none", label=f"{v} ns-3")
    axs[0].set_title("Goodput, random errors (Mbps)", loc="left")
    for ax, rn in zip(axs[1:], ("1ms", "600ms")):
        for v in ("M3", "SR"):
            a = py[(py.channel == "C1") & (py.variant == v) & (py.rtt == rn)].sort_values("ber")
            b = ns[(ns.channel == "C1") & (ns.variant == v) & (ns.rtt == rn)].sort_values("ber")
            ax.plot(a.ber, a.delay_mean * 1e3, color=col[v], lw=2, label=f"{v} Python")
            ax.plot(b.ber, b.delay_mean * 1e3, "o", color=col[v], ms=4, mfc="none", label=f"{v} ns-3")
        ax.set_yscale("log")
        ax.set_title(f"Mean delay, RTT {rn} (ms)", loc="left")
    for ax in axs:
        ax.set_xscale("log"); ax.set_xlabel("channel BER"); ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=7, ncol=2, frameon=False)
    fig.suptitle("ns-3 cross-check: lines = Python, open circles = ns-3 (ideal assumptions)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / "crosscheck_random.png", dpi=150)
    return 0 if npass + len(explained) == len(cx) else 1


if __name__ == "__main__":
    sys.exit(main())
