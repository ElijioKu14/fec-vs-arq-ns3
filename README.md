# When Does Error Correction Beat Retransmission? Part 2: ns-3 Simulation

An independent rebuild of the FEC vs. ARQ experiment in the **ns-3** network simulator (C++). Real packets, timers, ACKs and queues check the Python model from part 1, and then go beyond its simplifying assumptions.

This is part 2 of a three-part study of the same question:

| Part | Technique | Repository |
|---|---|---|
| 1 | Python bit-level simulation | [fec-vs-arq-python](https://github.com/ElijioKu14/fec-vs-arq-python) |
| **2** | **Independent cross-check in the ns-3 network simulator** (this repo) | [fec-vs-arq-ns3](https://github.com/ElijioKu14/fec-vs-arq-ns3) |
| 3 | Replay on real recorded bit errors (CRAWDAD dataset) | [fec-vs-arq-real-traces](https://github.com/ElijioKu14/fec-vs-arq-real-traces) |

## Key results

6,588 ns-3 runs.

| Check | Result |
|---|---|
| Decoder unit test (60,040 frames from the Python channel models) | **Identical verdicts in every frame** |
| Cross-check sweep | 4,455 runs, 445.5 million frames, 891 points |
| FEC/ARQ crossovers (45: random errors, 16-bit bursts, interleaved) | **44 within 3.1% of Python**; the remaining one is explained below |
| Goodput, all points | Median difference **0.11%**, 95th percentile 1.1% |
| Mean delay, all points | Median difference **0.01%**, 95th percentile 0.5% |
| Random-error crossover BER | 6.90×10⁻⁵ in ns-3 vs. 6.89×10⁻⁵ in Python |

**Beyond the Python assumptions.** With a realistic 64-frame window and ACKs that cross the same lossy channel, the window caps Selective Repeat on long links. On a clean link its goodput drops from 9.81 Mbps to **2.27 Mbps at 50 ms RTT** and **0.19 Mbps at 600 ms**, while Reed-Solomon FEC holds **8.75 Mbps**. FEC then wins goodput at every BER on the 50 and 600 ms links. Only on the 1 ms LAN does ARQ keep its lead, and there the crossover barely moves (6.90×10⁻⁵ to 6.69×10⁻⁵). Hybrid ARQ still loses no frames up to BER 3×10⁻³.

**Cross-check under the Python assumptions** (lines = Python, circles = ns-3):

<img src="results/crosscheck_random.png" width="720" alt="Goodput and delay, Python vs. ns-3">

**Realistic runs** (64-frame window, lossy ACKs):

<img src="results/realistic_goodput_delay.png" width="720" alt="Goodput and delay with a 64-frame window and lossy ACKs">

## What is simulated

- Two nodes on a 10 Mbps point-to-point link, with a one-way delay of RTT/2 (RTT 1, 50 and 600 ms).
- Each data frame is sized to its coded length on the wire: CRC frame 227 B, RS 255 B, BCH 276 B, Hamming 391 B, including the 2-byte PPP header.
- `FecChannelErrorModel` (in `fecarq.cc`) draws bit errors from the same random and Gilbert-Elliott models as part 1, as one continuous stream across all transmissions. It decodes each frame exactly like the Python fast path: Hamming table, BCH(63,51) syndrome table, Reed-Solomon t-limit and CRC-32 syndrome.
- Protocols: FEC only, Stop-and-Wait (window 1), Selective Repeat (unlimited window) and Hybrid ARQ with RS(255,227). Timeouts, link busy time and ACK transmission are all simulated.
- **Cross-check settings** match Python's assumptions: unlimited window and ACKs that are never lost. FEC runs with and without interleaving, and each frame is decided when its interleaver group completes.
- **Realistic settings:** finite windows (8, 64, 1024), lossy ACKs and finite transmit queues (16, 100, 1000 frames).

## Known, explained differences from Python

- **Interleaved RS, 99th-percentile delay, 1 ms LAN, 64-bit bursts.** Python gives every frame the mean interleaver wait, while ns-3 simulates each frame's own wait (up to a full group). The tail is therefore longer (7.0 vs. 5.4 ms at 10⁻²), and FEC never wins this metric in ns-3. This is the one crossover outside 3.1%.
- Where Python stopped early (100 lost frames per seed), its values carry about ±1% noise.
- **Selective Repeat on the 1 ms LAN:** ns-3 delay is up to 5% higher, because a retransmission waits for the frame already on the link. Python's formula leaves this out.
- 99th-percentile delay is a step function: where about 1% of frames need one more attempt, it can jump by one RTT either way.
- The largest goodput differences (about 15%) occur only where more than 99% of frames are lost.

## How to run

Needs Linux or WSL, g++ ≥ 11, Python 3, and cmake and ninja.

```bash
pip install --user cmake ninja
pip install -r requirements.txt
bash setup_ns3.sh                       # get ns-3.48, build it, install bin/fecarq (skips if already built)
python3 make_vectors.py results/vectors.csv
bin/fecarq --test=results/vectors.csv   # decoder unit test
python3 run_ns3.py                      # cross-check: 3,105 runs (add --budget 140 to work in steps)
python3 run_ns3.py --set interleave     # interleaver depths; Stop-and-Wait, Selective Repeat, Hybrid on bursts: 1,350 runs
python3 compare_ns3.py                  # writes results/crosscheck_*
python3 run_ns3.py --set realistic      # 64-frame window + lossy ACKs: 1,755 runs
python3 run_ns3.py --set sensitivity    # window 8/64/1024/unlimited × ACK loss: 216 runs
python3 run_ns3.py --set queue          # finite transmit queues 16/100/1000: 162 runs
python3 realistic_ns3.py                # writes realistic_*, sensitivity_*, queue_*
```

`setup_ns3.sh` uses `ns-3.48-src.tar.gz` if you place it next to the script; otherwise it clones the official `ns-3.48` release from the ns-3 GitLab. Run every command from the repository root.

## Files

| Path | Contents |
|---|---|
| `fecarq.cc` | The ns-3 program: link, error model, decoders, FEC/ARQ/Hybrid protocols |
| `setup_ns3.sh` | Builds ns-3 (only the needed modules) and installs `bin/fecarq` |
| `make_vectors.py` | Test vectors for the decoder unit test |
| `run_ns3.py` | Runs the sweeps (`crosscheck`, `interleave`, `realistic`, `sensitivity`, `queue`) |
| `compare_ns3.py`, `realistic_ns3.py` | Comparison with Python, summaries and figures |
| `python_sim/` | The part 1 simulator modules these scripts import |
| `python_reference/` | Part 1 results, used as the comparison baseline |
| `results/` | ns-3 results, summaries and figures |

## Tools used

ns-3 (C++) · Python · NumPy · pandas · Matplotlib · CMake

Data Communication course project, National Dong Hwa University (NDHU), 2026.
