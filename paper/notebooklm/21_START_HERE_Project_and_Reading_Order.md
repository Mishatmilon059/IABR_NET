START HERE: what this project is doing, and the order to read the papers (3 January 2027)

HOW TO ANSWER
Reply in simple Bangla with English technical terms. Explain every new term in plain words. Cite the source for every claim about a paper. If a source does not say something, say so. Do not present our results as final.

WHAT WE ARE DOING
Topic: finding the angle of arrival (AoA) and angle of departure (AoD) of each path in an analog mmWave MIMO link (16 transmit and 16 receive antennas, 3 paths).
The base paper (Lloria et al. 2026) measures all 256 beam pairs and uses a U-Net/ResNet to find the angles. We want to use only 32 or 64 beam measurements.
Our idea: a neural network (a transformer) looks at the measurements so far and chooses the next beams at both the transmitter and the receiver. A classical algorithm, NOMP, then computes the angles. The network does not replace NOMP; it gives NOMP better measurements.

RESEARCH QUESTION
At low SNR and with few pilots (32 or 64 beams), can a neural network choose beams at both ends so that NOMP finds each path's AoA and AoD more accurately than with classical beam-selection rules?

RESULTS SO FAR (preliminary; simulation; 2 trained networks, 2000 new scenes per SNR)
Pd = fraction of angles found within 1 degree. Best classical adaptive method vs our network + NOMP:
- 0 dB, 32 beams: 0.291 vs 0.371
- 0 dB, 64 beams: 0.534 vs 0.602
- 5 dB, 32 beams: 0.546 vs 0.596
- 10 dB, 64 beams: 0.885 vs 0.884 (no gain)
The gain is at low SNR only. The full 256-beam sweep is still better (0.689 at 0 dB). Our pass rule written beforehand was NOT met: 2 of 6 cases passed, 3 were needed.

WHAT IS NEXT
A full run on a bigger GPU: 3 new trainings, new test scenes, phase errors of 0, 1, 2 and 5 degrees (same model as Meneses-Albala et al. 2026), and classical methods with equal numbers of rounds. Not tested yet: gain error, unknown number of paths, larger arrays, real hardware.

READING ORDER
Step 1, the problem
1. Lloria et al., IEEE TVT 2026 (base paper). READ THIS FIRST: system model, beam sweep, Pd results.
2. Meneses-Albala et al., J. Supercomputing 2026: how phase error is added and how much it hurts.
Step 2, the classical tools
3. Mamandipoor et al., NOMP, arXiv 1509.01942: the algorithm that computes our angles.
4. Sun and Rappaport 2017, arXiv 1703.08227: classical adaptive beams at both ends, with per-path AoA and AoD.
5. Alkhateeb et al. 2014, arXiv 1401.7426: hierarchical beam search.
Step 3, the closest work, which decides our novelty
6. Khirwadkar et al., ICASSP 2025 (par.nsf.gov 10599162): learned receive beams, per-path AoA, no AoD.
7. Zhang et al., SPAWC 2025 (comm.utoronto.ca): transformer beams at both ends, but only beamforming gain, no angles.
8. Cheng et al., IEEE TWC 2024, doi 10.1109/TWC.2024.3391850: network chooses beams, MUSIC finds angles. Not in this notebook yet; needs BUET access. Must be read in full before we claim to be first.
9. Jiang, Sohrabi, Yu 2023, arXiv 2305.07130.
10. Ghaddar, Attiah, Yu 2026, arXiv 2604.17582: adaptive at both ends, not learned, sensing.
11. Sohrabi et al. 2022, arXiv 2112.04075: active sensing by learning.
Step 4, background, when needed
12. arXiv 2204.07738, 2012.13607, 2404.07604, 2403.00134, 1912.12738; not in this notebook: Koirala 2021, Seo 2016, Sant 2022.
13. Unknown noise and number of paths: NOMP-CFAR, arXiv 2210.10302. Algorithm unrolling: arXiv 1912.10557.
14. Hardware error sizes: Seo et al. 2024 and Bhatta et al. 2023 (PubMed Central).
15. Low-resolution ADC, an earlier side topic, read last: arXiv 1610.02735, 2307.00491, 2106.05490; Walden 1999 (not in this notebook).

WHAT TO LOOK FOR IN EACH PAPER
Are the beams adaptive? Learned? At one end or both? Several paths? Does it give AoA, AoD or both for each path? Is the angle restricted to a grid? Which SNR and how many pilots? Is NOMP a baseline?
