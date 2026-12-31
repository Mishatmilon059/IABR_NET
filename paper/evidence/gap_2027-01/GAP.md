# Research gap selected 2027-01-01: learned adaptive beam probing for multipath joint AoA/AoD

**Question.** With few pilots, where should the next beams point so that a gridless NOMP-type decoder recovers the AoA and AoD of EVERY path?
The network chooses the measurements; NOMP (Mamandipoor et al. 2016) decodes them. NOMP cannot make this choice, so the two are complementary.

Setting of all numbers: 16x16, L=3 known, ideal hardware, uniform angles with the 30-deg rule, continuous phase shifters, noise per measurement as in the
benchmark, Pd = angle components within 1 deg. T = total beam pairs; the published full sweep uses T=256. Adaptive arms need receiver-to-transmitter feedback.

## 1. Why the decoder is not the gap (headroom.py, 250 scenes/cell)
Multistart gives no visible gain over single-start NOMP; truth has a lower residual in only 0-3.6 % of scenes.

## 2. Beam choice is (headroom.py)
| SNR, T | random beams + NOMP | adaptive classical, 4 rounds | ORACLE pointing |
|---|---|---|---|
| 0 dB, 32 | 0.220 | 0.257 | 0.682 |
| 0 dB, 64 | 0.380 | 0.529 | 0.793 |
| 5 dB, 32 | 0.424 | 0.480 | 0.816 |
| 5 dB, 64 | 0.639 | 0.718 | 0.881 |
| 10 dB, 32 | 0.683 | 0.663 | 0.915 |
| 15 dB, 32 | 0.809 | 0.810 | 0.949 |

Oracle pointing is told the true angles, so it is an upper reference and is NOT reachable. Six hand-made adaptive rules (strong_classical.py) do not close the gap.
Half the pilots, classical adaptive (T=128, 4 rounds) vs full-sweep NOMP (T=256): 0.692/0.872/0.944/0.976 vs 0.671/0.818/0.909/0.941 at 0/5/10/15 dB (no CI computed for this pair).

## 3. Pilot network (pilot.py; MLP, about 6 min CPU, 1 training seed), confirmed on fresh seeds (confirm.py, 500 scenes/cell, arm fixed beforehand)
Difference is against the best of six classical arms in that cell.
| SNR, T | best classical | network top4 + 2 rounds | 95% CI of difference |
|---|---|---|---|
| 0 dB, 32 | 0.299 | 0.322 | [+0.004, +0.042] |
| 5 dB, 32 | 0.532 | 0.568 | [+0.018, +0.055] |
| 10 dB, 32 | 0.734 | 0.752 | [0.000, +0.036] borderline |
| 0 / 5 / 10 dB, 64 | 0.546 / 0.761 / 0.886 | 0.551 / 0.761 / 0.880 | ties |

The first look (pilot.py) showed up to +0.10; most of that vanished once classical arms got the same 2-round / 4-candidate options.
The network is told the noise level; the classical pointing rules are not. It only chooses one round. Not yet a publishable win.

## 4. Closest prior work (what each lacks)
- Sun & Rappaport, arXiv 1703.08227: adaptive, both ends, multipath, per-path AoA/AoD; NOT learned, no Newton refinement. **Closest; mandatory baseline.**
- Alkhateeb et al. 2014, arXiv 1401.7426: hierarchical adaptive, multipath; not learned, on-grid. Mandatory baseline.
- Sohrabi et al. JSAC 2022, arXiv 2112.04075: learned active sensing; AoA at one end; OMP baseline.
- Jiang, Sohrabi, Yu 2023, arXiv 2305.07130: learned, both ends, multipath (3 paths); outputs beamformers/gain, no per-path angles; OMP baseline.
- Jiang & Yu, arXiv 2403.00134: learned, both ends; outputs precoders/combiners.
- arXiv 2311.15292: learned, both ends, near field, LoS only.
- Lloria et al. TVT 2026: per-path AoA/AoD, full fixed 256-beam sweep.
- Khirwadkar, Rao, Pal, ICASSP 2025: learned, adaptive, multipath, per-path AoA; receive side only, on-grid. **Most dangerous.**
- Zhang, Yu, Zhu, Evans, SPAWC 2025: learned transformer, both ends, multipath; beamforming gain only.
- Ghaddar, Attiah, Yu, arXiv 2604.17582: both ends adaptive, multi-target; not learned, monostatic.
- Cheng et al., TWC 2024 (abstract only): learned beams + MUSIC, multi-source AoA. So "learned beams + classical decoder" alone is NOT novel.
Defensible wording: learned sequential design of BOTH beams for per-path joint AoA-AoD recovery in multipath with a gridless NOMP decoder under few pilots.
Still needed for the paper: a NON-ADAPTIVE learned codebook arm, and beams trained for gain (ping-pong style) as baselines.
Parts of the above were read as model-extracted summaries; re-check in the PDFs before quoting.

## 5. Go / no-go gate (fixed before the full training)
GO if, on fresh scenes and 3 training seeds, the network beats the best classical arm (including Sun & Rappaport and Alkhateeb) by >= +0.05 Pd with CI excluding 0
in at least 3 of the 6 cells {0,5,10 dB} x {T=32,64}, and is never significantly worse. Otherwise NO-GO.
