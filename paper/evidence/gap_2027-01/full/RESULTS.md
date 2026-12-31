# Full run: results so far (2027-01-01)
Classical arms finished (Kaggle CPU, 63 min). 1000 test scenes per cell, authors' scorer, ideal hardware, L=3 known. The network is NOT trained yet; no claim about it can be made.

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
- Network: queued, waiting for a Kaggle GPU slot. Score with `python score.py <classical dir> <network dir>`.
