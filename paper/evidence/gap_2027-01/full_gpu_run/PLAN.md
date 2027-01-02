# Plan for the full run (written 2 Jan 2027, before any result on these scenes)

**Question.** With few pilots (32 or 64 beam pairs instead of 256) and low SNR, can a network that picks the next transmit and receive beams from the measurements so far let NOMP recover the AoA and AoD of each path better than classical adaptive beam rules, and does that survive per-antenna phase error?

## What changes compared with the networks trained on 1 Jan 2027
| # | Change | Why |
|---|---|---|
| 1 | 60% of training scenes at -7 to 6 dB (rest -7 to 16 dB) | The gain appeared only at low SNR |
| 2 | Each training scene gets a phase error: max level drawn from 0 to 5 deg, then uniform per antenna, both ends, fixed for the whole scene | Same error model and the same largest level as Meneses-Albala et al. 2026 (Sec. 2.2: 1, 2, 5 deg). One network covers all levels; they fine-tuned one model per level |
| 3 | 8-beam rounds (up to 5 network rounds) also in training for 64 pilots | The best schedules used them, but training never had |
| 4 | Longer training: 30,000 + 40,000 steps (before: about 17,000 + 12,500) | More GPU available |
| 5 | Classical rules may use up to 6 adaptive rounds (before: 4) | Same maximum as the network |
| 6 | New test scenes, 2000 per SNR, and new validation scenes | The earlier test scenes have been looked at |

The network structure (4.8 M parameters) and the NOMP decoder are unchanged. NOMP is never told about the phase error, in any arm.

## What is compared, on the same scenes
- New network, seeds 10, 11, 12. Old networks, seeds 0 and 1, as the reference for changes 1-4 (all together, not separately).
- Pure classical adaptive rules: 108 configurations tuned per SNR, pilot count and phase error.
- The same rules started from the network's learned first beams. Shows how much of the gain is real adaptation.
- Fully fixed learned beams + NOMP (one seed, 60,000 steps).
- Random beams, the 256-beam sweep, and an oracle that is not reachable.

Phase error 0, 1, 2, 5 deg; SNR -5, 0, 5, 10, 15 dB. All of it is reported, including 10 and 15 dB where no gain is expected.

## Pass rule
Cells: SNR -5, 0, 5 dB x 32, 64 pilots (6 cells), noise level known. At 0 deg AND at 5 deg phase error, all of:
1. at least 4 of 6 cells with a mean gain of 0.05 Pd or more over the best pure classical arm, 95% CI above 0, and every seed above that arm;
2. at least 4 of 6 cells with the 95% CI above 0 against the classical rules started from the learned first beams;
3. no cell significantly below the best pure classical arm.

The low-SNR cells were chosen because of the 1 Jan results. That is why the scenes are new. Do not change the rule or the training length after seeing results.

## What this run does not answer
Gain error, unknown number of paths, more than 3 paths, other array sizes, and comparison with Pd values printed in the two base papers (they use the full sweep).
