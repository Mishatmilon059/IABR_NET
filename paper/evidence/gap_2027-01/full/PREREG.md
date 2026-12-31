# Written before any full-run result was seen (2027-01-01)
- Network arm: choose phase A (posterior pointing) or B (end-to-end) by mean VALIDATION Pd over 0/5/10 dB, one schedule per T, sigma known. Seeds 0,1,2. All other arms are also reported.
- Classical arm in each cell: the BEST TEST score among all classical arms run (validation-tuned nomp/mf/sbl adaptive from 81 configs, hierarchical adapted from Alkhateeb 2014 / Sun & Rappaport 2017, random beams). This favours the classical side.
- Same test scenes (1000 per cell, seeds 850000+snr), same NOMP decoder, same T for all arms. Scored with the benchmark authors' scorer.
- GO: mean over 3 seeds >= best classical +0.05 Pd with paired CI excluding 0 in >= 3 of 6 cells {0,5,10 dB} x {32,64}, and never significantly worse. Otherwise NO-GO.
- Secondary: sigma-blind network; -5 and 15 dB; T vs 256-beam full sweep.
