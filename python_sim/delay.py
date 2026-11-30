"""Timing model (bits take no time in Python, so delay is computed from counts).

Link rate R = 10 Mbps. RTT 1 ms (LAN), 50 ms (Internet), 600 ms (GEO).
Delay of a frame delivered correctly on attempt n:
  FEC (M1-M3)            T_f + T_int + RTT/2                       (n = 1)
  Stop-and-Wait (M5)     n*T_f + (n-1)*RTT + RTT/2
  Selective Repeat (M6)  n*T_f + (n-1)*RTT + RTT/2
  Hybrid ARQ (M7)        n*(T_f + T_int) + (n-1)*RTT + RTT/2
Link time used per attempt (-> goodput): T_f, except Stop-and-Wait: T_f + RTT.
T_int = mean interleaver latency (1.5*d - 1) codeword times (0 without interleaving).
Assumptions: ACKs error-free, decoding time 0, frames dropped after 8 attempts,
no queueing or re-sequencing delay, Selective Repeat window never limits the link.
Loss-aware: a frame that never arrives correctly has infinite delay; with more than
1 % loss there is no usable mean or 99th-percentile delay (NaN / inf).
"""
from __future__ import annotations

import numpy as np

from codes import PAYLOAD_BITS
from interleaver import latency

R = 10e6
RTTS = {"1ms": 1e-3, "50ms": 50e-3, "600ms": 600e-3}
LOSS_LIMIT = 0.01


def frame_time(bits: int) -> float:
    return bits / R


def attempt_delay(n, t_f, rtt, t_int=0.0):
    n = np.asarray(n, float)
    return n * (t_f + t_int) + (n - 1) * rtt + rtt / 2


def _summ(delays, counts, lost, total):
    """Mean over correct frames and 99th percentile with lost frames at +inf."""
    loss = lost / total if total else np.nan
    counts = np.asarray(counts, float)
    good = counts.sum()
    mean = float((delays * counts).sum() / good) if good and loss <= LOSS_LIMIT else np.nan
    order = np.argsort(delays)
    cum = np.cumsum(counts[order]) / total
    idx = np.searchsorted(cum, 0.99 - 1e-12)
    p99 = float(delays[order][idx]) if idx < len(cum) else np.inf
    return mean, p99, loss


def fec_metrics(frames, frame_errors, frame_bits, rtt, depth=1, cw_bits=None):
    t_f = frame_time(frame_bits)
    t_int = latency(depth, frame_time(cw_bits or frame_bits))
    d = np.array([t_f + t_int + rtt / 2])
    mean, p99, loss = _summ(d, [frames - frame_errors], frame_errors, frames)
    goodput = (frames - frame_errors) * PAYLOAD_BITS / (frames * t_f)
    return dict(goodput=goodput, loss=loss, delay_mean=mean, delay_p99=p99)


def arq_metrics(kind, hist, wrong, dropped, slots, slot_bits, rtt, depth=1, cw_bits=None):
    """hist[i] = frames delivered correctly on attempt i+1 (i = 0..7)."""
    hist = np.asarray(hist, float)
    frames = hist.sum() + wrong + dropped
    t_f = frame_time(slot_bits)
    t_int = latency(depth, frame_time(cw_bits or slot_bits)) if kind == "HARQ" else 0.0
    n = np.arange(1, len(hist) + 1)
    d = attempt_delay(n, t_f, rtt, t_int)
    mean, p99, loss = _summ(d, hist, wrong + dropped, frames)
    per_attempt = t_f + rtt if kind == "SW" else t_f
    goodput = hist.sum() * PAYLOAD_BITS / (slots * per_attempt)
    return dict(goodput=goodput, loss=loss, delay_mean=mean, delay_p99=p99)
