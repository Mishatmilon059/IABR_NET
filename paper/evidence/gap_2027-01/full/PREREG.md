# Written before any full-run result was seen (2027-01-01)
- Network arm: choose phase A (posterior pointing) or B (end-to-end) by mean VALIDATION Pd over 0/5/10 dB, one schedule per T, sigma known. Seeds 0,1,2. All other arms are also reported.
- Classical arm in each cell: the BEST TEST score among all classical arms run (validation-tuned nomp/mf/sbl adaptive from 81 configs, hierarchical adapted from Alkhateeb 2014 / Sun & Rappaport 2017, random beams). This favours the classical side.
- Same test scenes (1000 per cell, seeds 850000+snr), same NOMP decoder, same T for all arms. Scored with the benchmark authors' scorer.
- GO: mean over 3 seeds >= best classical +0.05 Pd with paired CI excluding 0 in >= 3 of 6 cells {0,5,10 dB} x {32,64}, and never significantly worse. Otherwise NO-GO.
- Secondary: sigma-blind network; -5 and 15 dB; T vs 256-beam full sweep.
- Amendment before any trained-network result (after a 1-minute GPU smoke run with 47 untrained steps): larger rounds (m = 8/16 at T=32, 16/24 at T=64) for speed, 240 + 200 min training, seeds 0 and 1 first. Seed 2 follows unless both seeds clearly miss the gate. Gate unchanged.

## Amendment 2 (2027-01-01 11:20), written AFTER seeing seeds 0 and 1 on the first test bank
What was seen: phase B, 2 seeds, wins 3 of 6 cells by +0.056 to +0.067 (barely over +0.05), 0 losses. See RESULTS.md.
- Bug found in `rollout` at inference: schedules with several equal rounds stopped after the first one, so those schedules were scored with FEWER pilots than T. The two schedules that were selected and tested used exactly T pilots, so the numbers above are valid. Training was not affected. Other schedules were unfairly handicapped on validation, so the schedule is re-selected on validation with the fixed code, now with an assert on the pilot count.
- Because the first bank has been looked at, the FINAL gate is judged on fresh scenes (bank2, split test2, seeds 860000+snr, 2000 per SNR), 3 seeds, phase B, sigma known, same rule (>= +0.05, CI excludes 0, in >= 3 of 6 cells, no significant loss), against the best purely classical arm chosen earlier on validation.
- Attribution controls (reported whatever they show): (1) classical adaptive rules started from the network's LEARNED first-round codebook, 162 configs tuned on validation; (2) a NON-ADAPTIVE fully learned codebook of T beams + NOMP, one seed. If (1) reaches the network, the gain comes from the codebook and not from learned adaptation, and the claim must change.

## Amendment 3 (1 Jan 2027, before any test2 result was seen)
The weekly Kaggle GPU quota (30 h) could not hold the 8 h confirmation run, so the owner asked for a short run now and the full run later on other hardware. `iabr-probing-net2` was stopped; no output was read from it.
- Short run (`k_net_short.py`): seeds 0 and 1 (already trained) on the fresh 2000 scenes per SNR, plus the non-adaptive learned codebook control trained for 90 min instead of 200 min.
- Seed 2 is postponed. The 3-seed gate is therefore NOT decided by this run; its result is an estimate of the gain only.
- The shorter training can only weaken the non-adaptive control, so a small network advantage over it is not conclusive.
