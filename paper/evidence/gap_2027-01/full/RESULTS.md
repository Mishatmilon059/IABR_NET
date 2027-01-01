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
