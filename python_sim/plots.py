"""All summary tables and figures, generated from the results CSVs only.

    python plots.py

Refine segments (results/refined_*.csv, seed + 1000*j) are added to their seed's row,
so refined points rest on 2x10^7 frames per seed.
Outputs: results/*_summary.csv, e2_best_depth.csv, e3_crossover.csv, e4_summary.csv,
e3_rs_depth64.csv, e5_summary.csv and results/figures/*.png.
"""
from __future__ import annotations

import math
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import delay as D
from codes import PAYLOAD_BITS, get_code
from arq import CRC_FRAME_BITS, HYB, MAX_ATTEMPTS
from run_experiment import BERS, BURSTS, DEPTHS, E3_DEPTH, RESULTS_DIR
from stats import pooled

warnings.filterwarnings("ignore", category=RuntimeWarning)
R = RESULTS_DIR
FIG = R / "figures"
K = PAYLOAD_BITS
KEYC = ["method", "channel", "ber", "burst", "depth", "seed"]
PT = ["method", "channel", "ber", "burst", "depth"]
NCOLS = [f"n{i}" for i in range(1, MAX_ATTEMPTS + 1)]
N_BOOT = 200

# categorical slots (reference palette, light mode), fixed per entity + marker as 2nd encoding
COL = {"M0": "#52514e", "M1": "#2a78d6", "M2": "#eb6834", "M3": "#1baf7a", "SW": "#eda100",
       "SR": "#e87ba4", "M7": "#008300"}
MRK = {"M0": "x", "M1": "o", "M2": "s", "M3": "^", "SW": "v", "SR": "D", "M7": "P"}
NAME = {"M0": "M0 none", "M1": "M1 Hamming (7,4)", "M2": "M2 BCH (63,51)", "M3": "M3 RS (255,223)",
        "SW": "M5 Stop-and-Wait", "SR": "M6 Selective Repeat", "M7": "M7 Hybrid ARQ"}
CHAN = [("C1", 0, "random errors")] + [("C2", L, f"bursts L = {L}") for L in BURSTS]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8984", "lines.linewidth": 2, "lines.markersize": 5,
                     "legend.frameon": False, "savefig.dpi": 150})


def fmt(x):
    if x is None or (isinstance(x, float) and (math.isnan(x))):
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.2g}" if x else "0"


# ------------------------------------------------------------------ loading
def load(name):
    p = R / name
    return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()


SUMS = ["frames", "frame_errors", "bit_errors", "detected_failures", "decoded_codewords", "slots", "wrong",
        "dropped"] + NCOLS + ["channel_bits", "channel_errors", "seconds"]


def apply_refined(df, ref):
    """Add the refine segments (seed + 1000*j, 10^6 frames each) to their seed's row."""
    if df.empty or ref.empty:
        return df, 0
    ref = ref.copy()
    ref["seed"] = ref.seed % 1000
    sums = [c for c in SUMS if c in df.columns]
    agg = ref.groupby(KEYC)[sums].sum().reset_index()
    m = df.merge(agg, on=KEYC, how="left", suffixes=("", "_x"))
    hit = m[sums[0] + "_x"].notna()
    for c in sums:
        m.loc[hit, c] = m.loc[hit, c] + m.loc[hit, c + "_x"]
    if "residual_ber" in m:
        m["residual_ber"] = m.bit_errors / (m.frames * K)
    m["measured_ber"] = m.channel_errors / m.channel_bits
    pts = m[hit].groupby(PT).ngroups
    return m[df.columns], pts


# ------------------------------------------------------------------ FEC summaries
def fec_summary(df):
    rows = []
    for k, g in df.groupby(PT):
        bits = (g.frames * K).sum()
        st = pooled(g.residual_ber.values, g.bit_errors.sum(), bits)
        fer = pooled((g.frame_errors / g.frames).values, g.frame_errors.sum(), g.frames.sum())
        rows.append(dict(zip(PT, k), seeds=len(g), frames=int(g.frames.sum()), frame_errors=int(g.frame_errors.sum()),
                         bit_errors=int(g.bit_errors.sum()), residual_ber=st["value"], residual_ber_ci=st["ci"],
                         residual_ber_upper=st["upper"], fer=fer["value"], fer_ci=fer["ci"],
                         detected_failures=int(g.detected_failures.sum()),
                         measured_ber=g.channel_errors.sum() / g.channel_bits.sum()))
    return pd.DataFrame(rows)


def best_depth(e2s):
    rows = []
    for m in ("M1", "M2", "M3"):
        for L in BURSTS:
            g = e2s[(e2s.method == m) & (e2s.burst == L)]
            tot = {d: g[g.depth == d].residual_ber.sum() for d in DEPTHS}
            best = min(tot.values())
            pick = min(d for d in DEPTHS if tot[d] <= best * 1.1 + 1e-300)
            rows.append(dict(method=m, burst=L, best_depth=pick, **{f"sum_resid_ber_d{d}": tot[d] for d in DEPTHS}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E3 metrics
def _counts(fec, arq):
    """Per-seed count arrays per (channel, burst, ber, method-variant)."""
    out = {}
    for k, g in fec.groupby(["channel", "burst", "ber", "method", "depth"]):
        g = g.sort_values("seed")
        out[k] = ("fec", g.seed.values, np.c_[g.frames.values, g.frame_errors.values])
    for k, g in arq.groupby(["channel", "burst", "ber", "method", "depth"]):
        g = g.sort_values("seed")
        out[k] = ("arq", g.seed.values, np.c_[g[NCOLS].values, g.wrong.values, g.dropped.values, g.slots.values])
    return out


def _metrics(kind, method, depth, c, rtt):
    """c: pooled counts row."""
    if kind == "fec":
        code = get_code(method)
        return {method: D.fec_metrics(c[0], c[1], code.frame_bits, rtt, depth, code.n_bits)}
    hist, wrong, dropped, slots = c[:MAX_ATTEMPTS], c[MAX_ATTEMPTS], c[MAX_ATTEMPTS + 1], c[MAX_ATTEMPTS + 2]
    if method == "M5M6":
        return {"SW": D.arq_metrics("SW", hist, wrong, dropped, slots, CRC_FRAME_BITS, rtt),
                "SR": D.arq_metrics("SR", hist, wrong, dropped, slots, CRC_FRAME_BITS, rtt)}
    return {f"M7d{depth}": D.arq_metrics("HARQ", hist, wrong, dropped, slots, HYB.frame_bits, rtt, depth,
                                         HYB.n_bits)}


def e3_table(fec, arq, weights=None, counts=None):
    """Long table: channel, burst, ber, rtt, variant, goodput, loss, delay_mean, delay_p99."""
    rows = []
    for (ch, L, p, m, d), (kind, seeds, arr) in (counts or _counts(fec, arq)).items():
        c = arr.sum(axis=0) if weights is None else weights[seeds] @ arr
        for rn, rtt in D.RTTS.items():
            for var, met in _metrics(kind, m, d, c, rtt).items():
                rows.append(dict(channel=ch, burst=L, ber=p, rtt=rn, variant=var, depth=d, **met))
    return pd.DataFrame(rows)


def _better(metric, f, a):
    """FEC value f beats ARQ value a by more than 1 %."""
    if metric == "goodput":
        return f > 1.01 * a
    if math.isinf(f) or math.isnan(f):
        return False
    return math.isinf(a) or math.isnan(a) or a > 1.01 * f


def _margin(metric, f, a):
    if metric == "goodput":
        return f / a - 1.01 if a > 0 else math.inf
    if not np.isfinite(f) or not np.isfinite(a):
        return math.nan
    return a / f - 1.01


def best_sides(t, metric):
    fec = t[t.variant.isin(["M1", "M2", "M3"])]
    arq = t[t.variant.isin(["SW", "SR"])]
    agg = "max" if metric == "goodput" else "min"
    def side(x):
        v = x.copy()
        if metric != "goodput":
            v[metric] = v[metric].fillna(np.inf)
        return v.groupby(["channel", "burst", "rtt", "ber"])[metric].agg(agg)
    return side(fec), side(arq)


def crossovers(t):
    rows = []
    for metric in ("goodput", "delay_mean", "delay_p99"):
        F, A = best_sides(t, metric)
        for (ch, L, rn), _ in F.groupby(level=[0, 1, 2]):
            f = F.loc[(ch, L, rn)].sort_index(); a = A.loc[(ch, L, rn)].sort_index()
            ps = f.index.values
            win = np.array([_better(metric, f[p], a[p]) for p in ps])
            x, note = math.nan, ""
            idx = np.flatnonzero(win)
            if len(idx) == 0:
                note = "ARQ better at every BER"
            else:
                i = idx[0]
                if i == 0:
                    x, note = ps[0], "FEC better from the lowest BER"
                else:
                    p0, p1 = ps[i - 1], ps[i]
                    m0, m1 = _margin(metric, f[p0], a[p0]), _margin(metric, f[p1], a[p1])
                    if metric != "delay_p99" and np.isfinite(m0) and np.isfinite(m1) and m1 != m0:
                        w = -m0 / (m1 - m0)
                        x = 10 ** (math.log10(p0) + w * (math.log10(p1) - math.log10(p0)))
                    else:
                        x = math.sqrt(p0 * p1)
                after = [p for p in ps[i:] if np.isfinite(a[p]) and not _better(metric, f[p], a[p])
                         and (a[p] > f[p] if metric == "goodput" else a[p] < f[p])]
                if after:
                    note = f"ARQ wins again from {after[0]:.2g}"
            rows.append(dict(channel=ch, burst=L, rtt=rn, metric=metric, crossover_ber=x, note=note))
    return pd.DataFrame(rows)


def bootstrap_crossovers(fec, arq, base):
    rng = np.random.default_rng(12345)
    seeds = sorted(set(fec.seed) | set(arq.seed))
    n = len(seeds)
    vals = {k: [] for k in base.set_index(["channel", "burst", "rtt", "metric"]).index}
    counts = _counts(fec, arq)
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        cx = crossovers(e3_table(None, None, w, counts))
        for _, r in cx.iterrows():
            vals[(r.channel, r.burst, r.rtt, r.metric)].append(r.crossover_ber)
    lo, hi, nb = [], [], []
    for _, r in base.iterrows():
        v = np.array(vals[(r.channel, r.burst, r.rtt, r.metric)], float)
        ok = v[np.isfinite(v)]
        nb.append(len(ok))
        lo.append(np.percentile(ok, 2.5) if len(ok) else math.nan)
        hi.append(np.percentile(ok, 97.5) if len(ok) else math.nan)
    return base.assign(ci_lo=lo, ci_hi=hi, boot_with_crossover=nb, n_boot=N_BOOT)


# ------------------------------------------------------------------ figures
def _logax(ax, y="log"):
    ax.set_xscale("log"); ax.set_yscale(y)


def fig_e1(s, nseeds):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for m in ("M0", "M1", "M2", "M3"):
        g = s[s.method == m].sort_values("ber")
        nz = g[g.bit_errors > 0]
        z = g[g.bit_errors == 0]
        axs[0].plot(nz.ber, nz.residual_ber, marker=MRK[m], color=COL[m], label=NAME[m])
        axs[0].scatter(z.ber, z.residual_ber_upper, marker="v", facecolor="white", edgecolor=COL[m], zorder=3)
        fz = g[g.frame_errors > 0]
        axs[1].plot(fz.ber, fz.fer, marker=MRK[m], color=COL[m], label=NAME[m])
    axs[0].plot(BERS, BERS, ls=":", color="#8a8984", lw=1)
    for ax, t in zip(axs, ("Residual BER (open ▽ = upper bound, no errors seen)", "Frame error rate")):
        _logax(ax); ax.set_xlabel("channel BER"); ax.set_title(t, loc="left")
    axs[0].legend()
    fig.suptitle(f"E1 - code strength on random errors ({nseeds} seeds per point)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "e1_code_strength.png"); plt.close(fig)


def fig_e2(s, e1s, nseeds):
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), sharey="row")
    ls = {4: "-", 16: "--", 64: ":"}
    shades = {4: 1.0, 16: 0.75, 64: 0.5}
    for r, p in enumerate((1e-3, 1e-2)):
        for c, m in enumerate(("M1", "M2", "M3")):
            ax = axs[r, c]
            for L in BURSTS:
                g = s[(s.method == m) & (s.burst == L) & np.isclose(s.ber, p)].sort_values("depth")
                y = np.where(g.bit_errors > 0, g.residual_ber, g.residual_ber_upper)
                ax.plot(g.depth, y, ls=ls[L], marker="o", color=COL[m], alpha=shades[L], label=f"L = {L}")
                zz = g.bit_errors.values == 0
                ax.scatter(g.depth.values[zz], y[zz], marker="v", facecolor="white", edgecolor=COL[m], zorder=3)
            ref = e1s[(e1s.method == m) & np.isclose(e1s.ber, p)]
            if len(ref):
                v = ref.residual_ber.iloc[0] or ref.residual_ber_upper.iloc[0]
                ax.axhline(v, color="#52514e", lw=1, ls="-.", label="same code, random errors")
            u = s[(s.method == "M0") & np.isclose(s.ber, p)].residual_ber.mean()
            ax.axhline(u, color="#8a8984", lw=1, ls=":", label="no coding")
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(DEPTHS, [str(d) for d in DEPTHS])
            ax.set_title(f"{NAME[m]}, p = {p:g}", loc="left")
            if r == 1:
                ax.set_xlabel("interleaver depth")
            if c == 0:
                ax.set_ylabel("residual BER")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"E2 - burst errors and interleaving (▽ = upper bound; {nseeds} seeds)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "e2_interleaving.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for c, m in enumerate(("M1", "M2", "M3")):
        ax = axs[c]
        g = e1s[e1s.method == m].sort_values("ber")
        ax.plot(g.ber, np.where(g.bit_errors > 0, g.residual_ber, np.nan), color="#0b0b0b", marker="o", label="random")
        for L in BURSTS:
            for d, st in ((1, ls[L]),):
                h = s[(s.method == m) & (s.burst == L) & (s.depth == d)].sort_values("ber")
                ax.plot(h.ber, np.where(h.bit_errors > 0, h.residual_ber, np.nan), ls=st, color=COL[m],
                        alpha=shades[L], marker="s", label=f"bursts L = {L}, no interleaving")
        _logax(ax); ax.set_title(NAME[m], loc="left"); ax.set_xlabel("average channel BER")
    axs[0].set_ylabel("residual BER"); axs[0].legend(fontsize=8)
    fig.suptitle("E2 - random vs. burst errors at equal average BER (missing points = no errors)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "e2_random_vs_burst.png"); plt.close(fig)


def fig_e3(t, hyb, metric, fname, title, nseeds):
    fig, axs = plt.subplots(4, 3, figsize=(12, 12), sharex=True)
    for r, (ch, L, cn) in enumerate(CHAN):
        for c, rn in enumerate(D.RTTS):
            ax = axs[r, c]
            g = t[(t.channel == ch) & (t.burst == L) & (t.rtt == rn)]
            for v in ("M1", "M2", "M3", "SW", "SR"):
                h = g[g.variant == v].sort_values("ber")
                y = h[metric] * (1e-6 if metric == "goodput" else 1e3)
                if metric != "goodput":
                    y = y.where(np.isfinite(y))
                ax.plot(h.ber, y, color=COL[v], marker=MRK[v], markevery=4, label=NAME[v])
            hh = hyb[(hyb.channel == ch) & (hyb.burst == L) & (hyb.rtt == rn) &
                     (hyb.variant == ("M7d1" if ch == "C1" else "M7d16"))].sort_values("ber")
            y = hh[metric] * (1e-6 if metric == "goodput" else 1e3)
            ax.plot(hh.ber, y.where(np.isfinite(y)) if metric != "goodput" else y, color=COL["M7"], ls="--",
                    marker=MRK["M7"], label=NAME["M7"] + (" (depth 16)" if ch == "C2" else ""))
            ax.set_xscale("log")
            if metric != "goodput":
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(f"RTT {rn}", loc="left")
            if c == 0:
                ax.set_ylabel(f"{cn}\n" + ("goodput (Mbps)" if metric == "goodput" else "delay (ms)"))
            if r == 3:
                ax.set_xlabel("channel BER")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"{title} ({nseeds} seeds; FEC at E3 depths; methods losing > 1 % of frames have no delay)",
                 x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)


def fig_e4(e4, nseeds):
    fig, axs = plt.subplots(2, 4, figsize=(14, 6), sharex=True)
    for c, (ch, L, cn) in enumerate(CHAN):
        g = e4[(e4.channel == ch) & (e4.burst == L) & (e4.rtt == "50ms")].sort_values("ber")
        for col, lab, colr, mk in (("hybrid", "M7 Hybrid ARQ", COL["M7"], MRK["M7"]),
                                   ("fec", "best FEC", COL["M3"], MRK["M3"]), ("arq", "best ARQ (SR)", COL["SR"], MRK["SR"])):
            axs[0, c].plot(g.ber, g[f"{col}_goodput"] / 1e6, color=colr, marker=mk, label=lab)
            axs[1, c].plot(g.ber, g[f"{col}_loss"].clip(lower=1e-9), color=colr, marker=mk, label=lab)
        axs[0, c].set_title(cn, loc="left"); axs[1, c].set_xlabel("channel BER")
        axs[0, c].set_xscale("log"); axs[1, c].set_xscale("log"); axs[1, c].set_yscale("log")
    axs[0, 0].set_ylabel("goodput (Mbps)"); axs[1, 0].set_ylabel("frame loss (1e-9 = none)")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"E4 - Hybrid ARQ vs. best FEC and best ARQ (RTT 50 ms; {nseeds} seeds)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "e4_hybrid.png"); plt.close(fig)


def fig_e5(s, nseeds):
    import e5
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cols = dict(zip(e5.SCHEMES, ["#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
    mk = dict(zip(e5.SCHEMES, ["x", "o", "s", "^", "v", "D"]))
    for sc in e5.SCHEMES:
        g = s[s.method == sc].sort_values("ber")
        lab = f"{e5.LABELS[sc]} ({g.overhead.iloc[0]:.0%})"
        axs[0].plot(g.ber, g.mean_abs_error.where(g.mean_abs_error > 0), color=cols[sc], marker=mk[sc], label=lab)
        axs[1].plot(g.ber, g.catastrophic_rate.where(g.catastrophic_rate > 0), color=cols[sc], marker=mk[sc], label=lab)
    for ax, t in zip(axs, ("Mean absolute error per float (clipped at 10)", "Catastrophic floats (rel. error > 100 %)")):
        _logax(ax); ax.set_xlabel("channel BER"); ax.set_title(t, loc="left")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"E5 - unequal protection for 32-bit floats ({nseeds} seeds; overhead in brackets)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "e5_unequal_protection.png"); plt.close(fig)


# ------------------------------------------------------------------ RS depth-64 sensitivity
def rs_depth64(e2, e3f, e3a):
    """Phase 3 sensitivity run: E3 on bursts with Reed-Solomon at interleaver depth 64 instead of 16
    (the E2 runs at depth 64, same seeds), coarse BER grid. Writes results/e3_rs_depth64.csv."""
    base = e3f[e3f.channel == "C2"]
    rs64 = e2[(e2.method == "M3") & (e2.depth == 64)]
    alt = pd.concat([base[base.method != "M3"], rs64[base.columns]], ignore_index=True)
    arq = e3a[e3a.channel == "C2"]
    ca, cb = crossovers(e3_table(base, arq)), crossovers(e3_table(alt, arq))
    j = ca.merge(cb, on=["channel", "burst", "rtt", "metric"], suffixes=("_rs_d16", "_rs_d64"))
    ta, tb = e3_table(base[base.method == "M3"], arq.iloc[:0]), e3_table(rs64, arq.iloc[:0])
    pts = ta.merge(tb, on=["channel", "burst", "ber", "rtt", "variant"], suffixes=("_d16", "_d64"))
    pts = pts[["channel", "burst", "ber", "rtt", "goodput_d16", "goodput_d64", "loss_d16", "loss_d64",
               "delay_mean_d16", "delay_mean_d64"]]
    j.to_csv(R / "e3_rs_depth64.csv", index=False)
    pts.to_csv(R / "e3_rs_depth64_points.csv", index=False)


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rf, ra = load("refined_fec.csv"), load("refined_arq.csv")
    e1, n1 = apply_refined(load("e1.csv"), rf)
    e2, n2 = apply_refined(load("e2.csv"), rf)
    e3f, n3 = apply_refined(load("e3_fec.csv"), rf)
    e3a, n4 = apply_refined(load("e3_arq.csv"), ra)
    print(f"refined points (2x10^7 frames per seed): E1 {n1}, E2 {n2}, E3 FEC {n3}, E3 ARQ/Hybrid {n4}")
    nseeds = int(e1.seed.nunique()) if len(e1) else 0

    e1s = fec_summary(e1); e1s.to_csv(R / "e1_summary.csv", index=False)
    fig_e1(e1s, nseeds)
    if len(e2):
        e2s = fec_summary(e2); e2s.to_csv(R / "e2_summary.csv", index=False)
        best_depth(e2s).to_csv(R / "e2_best_depth.csv", index=False)
        fig_e2(e2s, e1s, nseeds)
    if len(e3a):
        t3 = e3_table(e3f, e3a); t3.to_csv(R / "e3_summary.csv", index=False)
        hyb = t3[t3.variant.str.startswith("M7")]
        # E4: Hybrid vs best FEC (goodput) vs best ARQ (SR)
        rows = []
        for (ch, L, p, rn), g in t3.groupby(["channel", "burst", "ber", "rtt"]):
            fec = g[g.variant.isin(["M1", "M2", "M3"])].sort_values("goodput").iloc[-1]
            sr = g[g.variant == "SR"].iloc[0]
            for _, h in g[g.variant.str.startswith("M7")].iterrows():
                rows.append(dict(channel=ch, burst=L, ber=p, rtt=rn, hybrid_depth=h.depth,
                                 hybrid_goodput=h.goodput, hybrid_loss=h.loss, hybrid_delay_mean=h.delay_mean,
                                 fec_method=fec.variant, fec_goodput=fec.goodput, fec_loss=fec.loss,
                                 fec_delay_mean=fec.delay_mean, arq_goodput=sr.goodput, arq_loss=sr.loss,
                                 arq_delay_mean=sr.delay_mean))
        e4 = pd.DataFrame(rows); e4.to_csv(R / "e4_summary.csv", index=False)
        e4p = e4[((e4.channel == "C1") & (e4.hybrid_depth == 1)) | ((e4.channel == "C2") & (e4.hybrid_depth == 16))]
        fig_e4(e4p, nseeds)
        if len(e2):
            rs_depth64(e2, e3f, e3a)
    ff, fa = load("e3fine_fec.csv"), load("e3fine_arq.csv")
    if len(fa):
        tf = e3_table(ff, fa); tf.to_csv(R / "e3fine_summary.csv", index=False)
        cx = crossovers(tf)
        print(f"bootstrapping crossovers ({N_BOOT} resamples of the seeds) ...", flush=True)
        cx = bootstrap_crossovers(ff, fa, cx)
        cx.to_csv(R / "e3_crossover.csv", index=False)
        fig_e3(tf, hyb, "goodput", "e3_goodput.png", "E3 - goodput vs. BER", nseeds)
        fig_e3(tf, hyb, "delay_mean", "e3_delay_mean.png", "E3 - mean delay", nseeds)
        fig_e3(tf, hyb, "delay_p99", "e3_delay_p99.png", "E3 - 99th-percentile delay", nseeds)
    e5 = load("e5.csv")
    if len(e5):
        rows = []
        for (sc, p), g in e5.groupby(["method", "ber"]):
            fl = g.floats.sum()
            rows.append(dict(method=sc, ber=p, overhead=g.overhead.iloc[0], seeds=len(g), frames=int(g.frames.sum()),
                             floats=int(fl), residual_ber=g.bit_errors.sum() / (fl * 32),
                             catastrophic=int(g.catastrophic.sum()), catastrophic_rate=g.catastrophic.sum() / fl,
                             mean_abs_error=g.abs_err_sum.sum() / fl))
        e5s = pd.DataFrame(rows); e5s.to_csv(R / "e5_summary.csv", index=False)
        fig_e5(e5s, int(e5.seed.nunique()))
    print("figures:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))


if __name__ == "__main__":
    main()
