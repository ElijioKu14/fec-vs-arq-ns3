"""Decoder test vectors for the ns-3 unit test.

Error patterns are drawn from the Python channel models; each frame carries the
verdict the Python code gives it. The ns-3 decoder must reproduce every verdict.

    python make_vectors.py vectors.csv

Verdicts: 0 correct, 1 lost (FEC wrong or decoder failure) / resend (ARQ),
2 accepted by CRC-32 although wrong.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "python_sim"))
from arq import CRC_FRAME_BITS, SYNDROME, crc_slots, hybrid_slots  # noqa: E402
from channel import make_channel  # noqa: E402
from codes import PAYLOAD_BITS, get_code  # noqa: E402
from fec_sim import fec_batch  # noqa: E402

SETTINGS = [("C1", 1e-3, 0), ("C1", 3e-3, 0), ("C1", 1e-2, 0), ("C1", 3e-2, 0),
            ("C2", 1e-2, 4), ("C2", 1e-2, 16), ("C2", 1e-2, 64), ("C2", 3e-2, 16)]
FRAMES = 1500


def split(pos, F, nbits):
    fr, b = np.divmod(np.asarray(pos, np.int64), nbits)
    return [b[fr == i] for i in range(F)]


def main(out):
    rows = []
    for i, (ch, p, L) in enumerate(SETTINGS):
        for m in ("M1", "M2", "M3"):
            code = get_code(m)
            pos = make_channel(ch, p, L, 7000 + i).errors(FRAMES * code.frame_bits)
            fr, _, fail, _ = fec_batch(code, 1, pos, FRAMES)
            bad = np.zeros(FRAMES, bool)
            bad[fr] = True
            bad |= fail
            for f, e in enumerate(split(pos, FRAMES, code.frame_bits)):
                rows.append((m, int(bad[f]), e))
        pos = make_channel(ch, p, L, 7100 + i).errors(FRAMES * CRC_FRAME_BITS)
        acc, wrong = crc_slots(pos, FRAMES)
        for f, e in enumerate(split(pos, FRAMES, CRC_FRAME_BITS)):
            rows.append(("SR", 2 if wrong[f] else (0 if acc[f] else 1), e))
        pos = make_channel(ch, p, L, 7200 + i).errors(FRAMES * 2040)
        acc, _ = hybrid_slots(pos, FRAMES, 1)
        for f, e in enumerate(split(pos, FRAMES, 2040)):
            rows.append(("HARQ", 0 if acc[f] else 1, e))
    # CRC patterns built to be undetectable (zero syndrome): must be accepted although wrong
    rng = np.random.default_rng(7300)
    for _ in range(40):
        e = rng.choice(PAYLOAD_BITS, rng.integers(5, 40), replace=False)
        s = int(np.bitwise_xor.reduce(SYNDROME[e]))
        e = np.sort(np.r_[e, [PAYLOAD_BITS + j for j in range(32) if (s >> (31 - j)) & 1]])
        acc, wrong = crc_slots(e, 1)
        rows.append(("SR", 2 if wrong[0] else (0 if acc[0] else 1), e))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "expected", "positions"])
        for m, x, e in rows:
            w.writerow([m, x, " ".join(str(int(v)) for v in e)])
    print(f"{len(rows)} frames written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vectors.csv")
