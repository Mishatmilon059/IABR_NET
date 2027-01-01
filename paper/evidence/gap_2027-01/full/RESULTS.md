# Full run: results so far (2027-01-01)
Classical arms finished (Kaggle CPU, 63 min). 1000 test scenes per cell, authors' scorer, ideal hardware, L=3 known. Network: seeds 0 and 1 done; seed 2 and fresh-scene confirmation running. PROVISIONAL.

"Best adaptive" is the best TEST score of 4 validation-tuned arms (from 81 configs) and 2 hierarchical arms, so it is slightly optimistic for the classical side.

| SNR | T | random beams + NOMP | best classical adaptive | oracle pointing (not reachable) | full sweep, 256 beams |
|---|---|---|---|---|---|
| 0 | 32 | 0.222 | 0.300 | 0.703 | 0.706 |
| 0 | 64 | 0.406 | 0.531 | 0.792 | 0.706 |
| 5 | 32 | 0.440 | 0.545 | 0.822 | 0.821 |
| 5 | 64 | 0.631 | 0.757 | 0.875 | 0.822 |
| 10 | 32 | 0.664 | 0.752 | 0.894 | 0.891 |
| 10 | 64 | 0.784 | 0.879 | 0.923 | 0.889 |

(-5 and 15 dB: `results_full/scored_classical_only.json`.) Best adaptive minus random is +0.06 to +0.13, every 95% CI above 0.

- Adaptivity itself is worth a lot, WITHOUT any learning. The network has to add to that.
- To pass, the network needs about 0.350 / 0.581 / 0.595 / 0.807 / 0.802 / 0.929 in at least 3 of these 6 cells. At 10 dB T=64 that is above the oracle, so this cell cannot be won.
- The hierarchical arms are OUR adaptation of Alkhateeb 2014 / Sun & Rappaport 2017 to 1 RF chain and this budget, and are often below random beams. They are not a reproduction, so do not write "we beat Alkhateeb / Sun & Rappaport".

## Network, seeds 0 and 1 (provisional, first test bank, sigma known, phase B)
| SNR | T | best classical | network (mean of 2 seeds) | difference | 95% CI (scenes) |
|---|---|---|---|---|---|
| 0 | 32 | 0.300 | 0.367 | +0.067 | [+0.053, +0.081] |
| 0 | 64 | 0.531 | 0.588 | +0.056 | [+0.043, +0.070] |
| 5 | 32 | 0.545 | 0.601 | +0.056 | [+0.042, +0.070] |
| 5 | 64 | 0.757 | 0.779 | +0.021 | [+0.010, +0.032] |
| 10 | 32 | 0.752 | 0.781 | +0.029 | [+0.017, +0.040] |
| 10 | 64 | 0.879 | 0.883 | +0.004 | [-0.004, +0.011] |

- 3 wins at the +0.05 threshold, 0 losses: would pass, but only just, and the gate needs 3 seeds.
- Blind to the noise level the network is almost unchanged (within 0.006 in these cells).
- Phase A (posterior pointing only) gives +0.00 to +0.04 and does not pass. The end-to-end beams matter.
- The selected schedules let NOMP, not the network, aim the LAST round (T=32: 16 learned fixed + 8 network + 8 NOMP-aimed).
- OPEN: how much of the gain is the learned first-round codebook rather than learned adaptation. Controls running (PREREG.md, amendment 2).
- A rollout bug under-counted pilots for some non-selected schedules; see PREREG.md. It does not affect the table.

## Short confirmation run: FRESH scenes (bank2 test2, 2000 per SNR), seeds 0 and 1, sigma known. Supersedes the provisional table above.
| SNR | T | best pure classical | classical started from the learned first beams | fully fixed learned beams + NOMP (90 min training) | network (2 seeds) | network - pure classical [95% CI] | network - classical with learned first beams [95% CI] | 256-beam sweep |
|---|---|---|---|---|---|---|---|---|
| -5 | 32 | 0.130 | 0.129 | 0.084 | 0.182 | +0.052 [+0.044, +0.061] | +0.053 [+0.045, +0.062] | 0.497 |
| -5 | 64 | 0.296 | 0.293 | 0.202 | 0.375 | +0.079 [+0.069, +0.089] | +0.081 [+0.071, +0.091] | 0.498 |
| 0 | 32 | 0.291 | 0.313 | 0.239 | 0.371 | +0.080 [+0.070, +0.090] | +0.059 [+0.049, +0.069] | 0.687 |
| 0 | 64 | 0.534 | 0.548 | 0.437 | 0.602 | +0.069 [+0.059, +0.078] | +0.054 [+0.045, +0.063] | 0.689 |
| 5 | 32 | 0.546 | 0.567 | 0.485 | 0.596 | +0.049 [+0.039, +0.060] | +0.029 [+0.019, +0.039] | 0.820 |
| 5 | 64 | 0.752 | 0.767 | 0.647 | 0.777 | +0.025 [+0.018, +0.033] | +0.010 [+0.003, +0.017] | 0.827 |
| 10 | 32 | 0.758 | 0.772 | 0.704 | 0.779 | +0.021 [+0.013, +0.029] | +0.008 [+0.000, +0.015] | 0.896 |
| 10 | 64 | 0.885 | 0.892 | 0.805 | 0.884 | -0.001 [-0.007, +0.004] | -0.009 [-0.014, -0.003] | 0.899 |
| 15 | 32 | 0.872 | 0.883 | 0.839 | 0.887 | +0.015 [+0.009, +0.021] | +0.004 [-0.002, +0.010] | 0.945 |
| 15 | 64 | 0.949 | 0.948 | 0.894 | 0.940 | -0.009 [-0.013, -0.005] | -0.008 [-0.012, -0.004] | 0.947 |

- **Preregistered gate: NOT met on these two seeds.** Two of six cells reach +0.05 (0 dB, both T). 5 dB T=32 gives +0.049, just below. No significant loss in the six cells. The gate formally needs seed 2, which was postponed (Amendment 3).
- Blind to sigma the count is 3 of 6, but the gate was fixed as sigma known, so this is not a pass.
- The effect is real and grows as SNR falls: at 0 dB +0.07 to +0.08. At -5 dB it is +0.05 (T=32) and +0.08 (T=64); -5 dB was not a gate cell, so this is exploratory.
- Attribution: against the stronger control the gain is +0.054 to +0.059 at 0 dB and +0.029 at 5 dB T=32, about 0.01 at 5 dB T=64 and 10 dB T=32, and the network LOSES by 0.009 at 10 dB T=64. So at low SNR most of the gain is adaptation, not the first beams.
- At 15 dB T=64 the network is significantly worse than pure classical (-0.009).
- Fixed learned beams are far below the network (-0.05 to -0.17), but that control had 90 min of training against 440 min for the network.
- The network never reaches the 256-beam sweep. At 0 dB with a quarter of the beams it is 0.086 below.
- Confound to close: the re-selected schedules use up to 6 adaptive rounds after the first beams; the classical search allowed at most 4. Validation usually chose 1 or 2 rounds for the classical arms, so more rounds probably would not help them, but this must be tested. More rounds also cost feedback.
- test2 has now been seen. The full run needs a new bank, and any new gate must be written down before it.
