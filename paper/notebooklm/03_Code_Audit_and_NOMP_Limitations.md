# Original-code audit and NOMP limitations study

Audit of the original IABR-Net v2 code (no bug found; design weaknesses listed) and a literature study of realistic NOMP limitations with a decoder plan.


---

## SOURCE FILE: CODE_AUDIT.md
(original path: paper/evidence/audit_2026-11/CODE_AUDIT.md)

# Code audit of the original IABR-Net v2 pipeline (read-only; 2026-11-10)

Scope: physics and dataset generation, labels, network design, training setup, decoder, metric. Files audited: `IABR_v2_extracted/IABR_v2/notebook_src.py`, `iabr2_sim.py`, `dldoa_dataset_generation.py`, `TVT_Blob_Inference.py`. Checks were run on the official bank (8000 scenes) unless stated. "[code]" = read from source, "[run]" = measured. Audit scripts: scratchpad `audit/a1.py` to `a4.py` (not saved in the repo).

**Bottom line: no bug in the physics, labels, metric or decoder.** The network-only score of 0.4507 comes from two design choices (no sub-cell supervision, and a probability-domain parabola read-out). Network + decoder sits below NOMP because the IABC corrector perturbs ideal-hardware data and because NOMP is already close to a single-path reference at 5 dB and above.

## Findings

| # | Item | Severity | Evidence | Fix / impact |
|---|---|---|---|---|
| 1a | Steering vectors, channel, codebooks | OK | Same formulas as the benchmark generator; W, F unitary to 2e-15 [run] | none |
| 1b | Noise / SNR definition | OK | LS residual at true angles gives noise variance 10.01 / 1.000 / 0.00316 at -10 / 0 / 25 dB = 10^(-SNR/10) [run]. SNR is pre-beamforming; matched-filter SNR of a path = SNR + 24.1 dB + 10 log10(abs(alpha)^2) | Paths with matched-filter SNR below 13 dB: 90% / 52% / 21% / 7% at -10 / -5 / 0 / 5 dB (Monte Carlo): the low-SNR floor for every method |
| 1c | Path gains CN(0,1/L), strongest first | OK | LS powers at >=20 dB: 0.608 / 0.273 / 0.107 vs theory 0.611 / 0.278 / 0.111 | none |
| 1d | Minimum-separation rule | OK (benchmark quirk) | 30 deg Euclidean in the (AoD, AoA) plane, not in beam space; 2.6% of paths have another within 2 heat cells; 27.9% share a row/column with another | feeds finding 5b |
| 1e | Endfire | OK, inherent | 11.5% of angle components within 10 deg of endfire; u=+pi and -pi are the same atom but 180 deg apart in the metric | all methods affected equally |
| 1f | Impairment model | MINOR (realism) | Fresh random per-antenna errors every scene; real arrays are static | train/evaluate with errors fixed per device |
| 2a | Angle -> cell -> angle mapping | OK | No half-cell bias, no axis swap, wrap correct | none |
| 2b | Heat target has no sub-cell information | **MAJOR design** | Gaussian centred on the rounded cell, identical for any position within +-0.5 cell. A perfect copy of the target scores 0.3353 at G=32 (0.158 at 16, 0.663 at 64, 0.833 at 128, 0.912 at 256) | caps network-only |
| 2c | Cell size vs the 1-degree tolerance | **MAJOR design** | One 32-grid cell = 3.58 deg at broadside, 7.2 deg at 30 deg, 20.6 deg at 10 deg from endfire | read-out needs about 0.05 cell rms for Pd 0.91 |
| 3a | Circular padding | OK | DFT beam index is periodic in u | none |
| 3b | Receptive field / input scaling | OK | 21 3x3 convs, RF 43 > 16, SE global pooling; scaling input x37 changes heat by 2e-6 | none |
| 3c | No offset head; focal loss on rounded cell only | **MAJOR design** | no regression term | same as 2b |
| 3d | Batch norm train/eval | OK | CPU eval reproduces the cached heat to 3e-4 | none |
| 3e | lam_imp = 50 with IABC | MINOR | impairment loss flat at 4.2e-3 from step 16k to 48k: IABC learns almost nothing | wasted, not harmful |
| 3f | IABC on ideal hardware | MAJOR (known) | Changes Ht by 0.11% energy. NOMP on Ht 0.7581; on Hc 0.7548; dual 0.7551; dual without IABC 0.7580 | -0.003; bypass or gate IABC |
| 3g | Capacity / training length | MINOR, open | heat loss 0.527 at 16k, 0.520 at 24k, 0.515 at 48k: last 32k steps bought almost nothing | more steps will not help; more capacity untested |
| 4a | Train vs test distribution | MAJOR design (cost not measured) | L uniform 1..9, SNR -15..24, 80% impaired: only about 1.9% of training samples match the test condition (L=3, ideal, -10..24 dB) | needs a retrain to quantify |
| 4b | Seeds | MINOR | worker RNG mixes in os.urandom, so training is not reproducible; overlap with test banks impossible in practice | use a fixed seed sequence |
| 5a | Read-out parabola fitted to probabilities | **MAJOR, free fix** | integer cell 0.2956; parabola on probability 0.4507 (reproduces the reported figure); on log-probability 0.5421; on logit 0.4565; 3x3 centroid 0.4806 | +0.091 by changing one line |
| 5b | 3x3 NMS and sidelobe masking | MAJOR for detection | at >=15 dB the network misses 89 of 9000 paths, NOMP 13. Miss rate with another path within 2 cells: 33.6% vs NOMP 1.9% | caps detection near 0.99 |
| 5c | NOMP maths | OK | derivatives and sign conventions checked by hand | none |
| 6a | Metric | OK | 1-degree threshold in angle, Hungarian matching | none |
| 6b | Paper-style Pd favours the U-Net | MINOR | scenes with fewer than L detections dropped: U-Net 0.7366 paper vs 0.6940 strict; network and NOMP always return L | quote strict Pd alongside |

## Decomposition of the network-only score (0.4507)

| Step | Pd |
|---|---|
| Perfect localisation of every true path | 1.000 |
| Oracle sub-cell offset on peaks within 1 cell of a true path (detection only) | 0.8879 |
| Actual read-out (parabola on probability) | 0.4507 |

Detection loss 0.112; localisation loss 0.437. The problem is resolution, not missed peaks.

| SNR (dB) | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|---|---|
| Network detection within 1 cell | 0.501 | 0.767 | 0.906 | 0.959 | 0.977 | 0.991 | 0.989 | 0.991 |
| NOMP detection within 1 cell | 0.510 | 0.776 | 0.920 | 0.968 | 0.990 | 0.998 | 0.998 | 0.999 |
| Network-only Pd | 0.252 | 0.455 | 0.554 | 0.541 | 0.503 | 0.451 | 0.428 | 0.424 |
| Network sub-cell error (rms cells, log fit) | 0.275 | 0.201 | 0.160 | 0.150 | 0.153 | 0.171 | 0.179 | 0.184 |
| NOMP sub-cell error (rms cells) | 0.272 | 0.187 | 0.134 | 0.095 | 0.063 | 0.043 | 0.038 | 0.028 |

Why network + decoder cannot exceed NOMP: paths found only by the network are 0.7% of all paths (3.2% at -10 dB, 0.0% at 20-25 dB); paths found only by NOMP are 1.7%. IABC accounts for the whole dual deficit (0.7551 with, 0.7580 without, NOMP 0.7581). From 5 dB upward NOMP is close to an interference-free single-path reference (computed CRB-Gaussian figure: 0.800 mean vs NOMP 0.758; not a valid bound at low SNR).

## Five most valuable network-side changes

1. Fit the parabola to log-probability (notebook_src.py lines 658-661): network-only 0.4507 -> 0.5421, measured, no retraining.
2. Supervise the sub-cell position: offset-regression head (loss weighted by 1/sin(theta)) or a continuous-centre Gaussian on a 64 or 128 grid (ceiling 0.663 / 0.833). Expected network-only about 0.6-0.7 if the head reaches about 0.1 cell rms (a projection, not a measurement).
3. Fix close-path and sidelobe misses: detect-subtract-redetect instead of 3x3 NMS, plus an oversampled beam-image input channel (gain at most about +0.01 network-only).
4. Bypass or gate IABC on clean inputs: +0.003 (dual 0.7580 from the existing cache).
5. Match training to the task: raise the share of L=3, clean, -10..25 dB samples from 1.9%; stop at about 16k steps. Effect unmeasured.

Realistic expectation: network-only can reach perhaps 0.6-0.7 and network + decoder can reach parity with NOMP (0.758). Nothing found suggests a network-side change that beats NOMP on ideal hardware by more than a few thousandths.

## Not verified

The cost of the train/test mismatch (4a) and whether a larger trunk breaks the 0.515 loss plateau (3g); the benchmark paper's own SNR definition (only checked against the local generator copy); the U-Net port origin; self-calibration and impaired-hardware banks; GPU nondeterminism. The Pd estimates for changes 2, 3 and 5 are projections from measured ceilings, not trained results.


---

## SOURCE FILE: NOMP_LIMITATIONS_AND_DECODER_PLAN.md
(original path: paper/evidence/audit_2026-11/NOMP_LIMITATIONS_AND_DECODER_PLAN.md)

# NOMP limitations under realistic conditions and a decoder plan (literature study, 2026-11-10)

No code was run for this study. "Project" = verified numbers from the notes under `paper/evidence`. Wording of quotes must be re-checked against the PDFs before use. Realistic means datasheet-level hardware (Axiro F5288 short-form datasheet, Rev. 2.00: about 1 / 1.4 deg typical TX / RX RMS phase error, 0.14 / 0.09 dB typical gain-step error) and uncalibrated research parts at most about 3-8.5 deg and 0.6-3 dB (Bhatta et al., Sensors 2023, doi 10.3390/s23136124; Seo et al., Sensors 2024, doi 10.3390/s24041087).

## 1. NOMP's own stated assumptions and limitations

- Separation: "Without a minimum frequency separation condition, the estimation problem can be hopelessly ill-posed." (Sec. II-C; re-check wording).
- Noise level: the stop threshold depends on sigma^2 (Sec. III-A); no estimator is specified.
- Detection theory assumes earlier tones were found correctly; miss analysis models noise only.
- Convergence theory is called pessimistic; the project found the bound vacuous at oversampling 4.
- Compressive measurements (Sec. VII): M = 64 of N = 256 random measurements, K = 13 near the CRB, K = 16 large errors.
- Scope: 1-D, one snapshot, white Gaussian unquantised noise, known measurement matrix; no ADC, phase drift, hardware or wideband model.
- Cost: cyclic refinement dominates, O(Rc Rs K^2 N).

Follow-ups: NOMP-CFAR (Xu et al., IEEE TAES 2023; about 1 dB cost for unknown noise), MNOMP (arXiv 1802.01266), enhanced MNOMP (arXiv 2607.17308, abstract only: grid-restricted detection), GNOMP (Zhu et al., IEEE TAES 2026: few-bit losses 4.8 / 2.3 / 0.9 dB at 1 / 2 / 3 bits in one scenario), Han et al. JSAC 2020 (NOMP over 5 minutes vs YOLO + Newton under 2 s at M = N = 128, L = 10; accuracy "nearly the same"), Li et al. TWC 2025 (near-field NOMP needs an exhaustive polar search; keypoint network about 5 dB NMSE better only after a small NOMP refiner), Marzi / Rasekh / Madhow compressive-beacon work.

## 2. Ranked realistic limitation scenarios

| # | Scenario | Why NOMP degrades | Evidence | Classical fix | Learned advantage in the literature | Expected gain | Difficulty |
|---|---|---|---|---|---|---|---|
| 1 | 1-2-bit ADC with unknown noise level | Gaussian likelihood wrong; noise level not identifiable at 1 bit | Project: 1-bit/15 dB NOMP 0.191, quantiser ML 0.540, network seeds + ML 0.572 (+0.032*, replicated) | Strong: GNOMP, multi-start quantiser ML, EM-VAMP (GNOMP-2D and EM-VAMP not yet run) | Unfolded 1-bit nets match their parents (Hu 2025); LoRD-Net's gap is partly a weak baseline | +0.03 Pd in one cell, ties elsewhere; about 5x cheaper than multi-start ML | Medium |
| 2 | Reduced overhead (16-64 of 256 beam pairs) | No FFT periodogram; high sidelobes; lost beamforming gain | NOMP Sec. VII (K = 16 fails at M/N = 1/4, 1-D); no project data | Medium-strong: compressive NOMP (Marzi), hierarchical search (Alkhateeb 2014), posterior matching (Chiu 2019) | Yes but never against NOMP: Sohrabi 2021, Heng et al., Abdallah 2021 | Unknown | Medium-high |
| 3 | Phase incoherence across the sequential sweep (CFO, phase noise, Doppler) | Atoms assume one constant phase per path | Project: NOMP -0.08 (20 deg), -0.17 (30 deg) at 15 dB; network seeds +0.016 / +0.046 over NOMP, but a phase-noise-aware ML beats the network alone by 0.011-0.026 | CFO as an extra parameter (Swift-Link), phase-aware ML, power-only phase retrieval + NOMP | None | +0.01-0.05 over NOMP, about +0.01 over the matched classical ML | Medium |
| 4 | Clustered / diffuse multipath | Point-path model wrong; model order ill-defined | Project, two paths at 15 dB: NOMP Pd 0.995 (10 deg apart) ... 0.50 (1 deg); every network worse. 3GPP TR 38.901: 12-20 clusters, 20 rays each (partial source) | Partial | None vs NOMP | Unknown | High |
| 5 | Unknown L, weak paths, unknown noise | Threshold needs sigma^2; grid-restricted test | Project M7: P(correct L) blind CFAR 0.933, MDL 0.922, CNN count 0.868 at 15 dB | Strong: NOMP-CFAR, MDL | DeepFreq etc. beat AIC/MDL, none tested against CFAR | about zero at high SNR | Low |
| 6 | Latency at 64-256 antennas | Cost grows with L, grid size, dimensions | Han 2020; project at 16x16: NOMP 5-7 ms, network pipelines 12-100 ms | Coarse-to-fine grids | Yes (speed only) | Speed only | Medium |
| 7 | Low SNR on ideal hardware | Threshold effect of the ML objective | Project: oracle +0.027, legal rules +0.0007 | none needed | none without the benchmark prior | about zero | not a target |
| 8 | Datasheet-level hardware errors; quantised phase shifters | Small dictionary mismatch | Project: 0.751 -> 0.745 (5 deg), 0.734 (8 deg); perfect corrector +0.004; known quantised codebook closes 93-100% | Complete | not needed | zero | not a target |
| 9 | Beam squint, near field at 16 elements | Extra parameter per path | Squint at most 6% of a DFT bin (400 MHz at 28 GHz, calculation); NOMP loses 0.06 only at 0.5 m | Add the parameter | Li 2025 only at N = 1024 | zero at this size | not a target |

## 3. Most defensible target scenarios

A. Few-bit ADC (1-2 bit) with unknown noise level and unknown L: the only setting with a verified, replicated project win. Baselines needed: GNOMP extended to 2-D (CFAR and known-L), multi-start quantiser ML with a +-5 dB mismatch arm, EM-VAMP-seeded ML, SBRI-X (1 bit), NOMP, NOMP-CFAR. Decisive control: learned seeds vs EM-VAMP seeds.
B. Reduced-overhead sweep (16-64 of 256 pairs), multi-path, unknown L: no learned method has been compared with compressive NOMP. Run a truth-seeded headroom check first; if the oracle gap is small, drop it.
C. Phase-incoherent sweep (phase constant within a burst, random across bursts, plus residual CFO), possibly combined with B; expect small margins over a matched classical model.
Clustered channels and unknown L: robustness section only (project data show NOMP beats networks on close pairs and blind CFAR beats the CNN count).

## 4. Recommended decoder: proposal network + unfolded NOMP + model-based verification

1. Input (model-based): back-project the measurements through the known codebook onto a 64x64 (u, v) map so one network serves any number of measurements; channels: real, imaginary, magnitude, noise estimate, bit depth, sweep mask.
2. Proposal network (learned): small CNN giving a centre heatmap, a sub-bin offset, a confidence per candidate (CenterNet / DeepFreq style).
3. Unfolded NOMP refinement (model-based, few learned scalars): cyclic Newton steps on the true likelihood (exact cell likelihood for quantised data). Do NOT learn the step: the project's learned step correlated 0.91-0.92 with Newton. Learn only per-layer damping and an effective noise level via a small hypernetwork (HyperLISTA-style).
4. Add / prune / stop: residual test (NOMP-CFAR or GNOMP Rao test) plus a learned confidence score.
5. Output and loss: set of (u, v, gain, confidence); Hungarian-matched set loss + heatmap and offset losses + a smoothed hit-rate term; bias control (Diskin et al. 2023).
6. Training data: L from 0 to 8, separations down to below a beamwidth, path powers up to 25 dB apart, clustered channels, SNR -10..25 dB, 16-256 measurements, 1-3 bits and unquantised, realistic hardware errors only.
7. Mandatory controls: same refinement from non-learned seeds (FFT peaks, EM-VAMP); oracle-selection ceiling; off-prior test banks.

## 5. Verified references (V = text read; A = abstract/metadata only)

NOMP (Mamandipoor, Ramasamy, Madhow, IEEE TSP 64(19), 2016, arXiv 1509.01942, V). NOMP-CFAR (Xu et al., arXiv 2210.10302, V in notes). GNOMP (Zhu et al., IEEE TAES 62, 2026, arXiv 2307.00491, V in notes). MNOMP (Zhu, Han, Blum, Xu, arXiv 1802.01266, V; venue unverified). Enhanced MNOMP (arXiv 2607.17308, A). Marzi, Ramasamy, Madhow (IEEE JSTSP 2016, arXiv 1506.05367, V). Rasekh, Madhow (arXiv 1801.06608, V). Swift-Link (Myers, Mezghani, Heath, IEEE TSP, arXiv 1806.02005, V). Han et al. (IEEE JSAC 38(9), 2020, arXiv 2002.09858, V). Li et al. (IEEE TWC 24(7), 2025, arXiv 2501.11844, V). Sohrabi, Chen, Yu (arXiv 2012.13607, V). Heng, Mo, Andrews (arXiv 2107.13121, A). Alkhateeb et al. (arXiv 1401.7426, A). Chiu, Ronquillo, Javidi (IEEE JSAC, A). Abdallah et al. (IEEE TWC 2021, arXiv 2102.10847, V in notes). 3GPP TR 38.901 (partial, via a mirror). Akdeniz et al. (arXiv 1312.4921, V). Samimi, Rappaport (arXiv 1510.03081, V). Giordani et al. (arXiv 1804.01908, V). Wang et al. (arXiv 1708.07605, A). Cui, Dai (arXiv 2108.07581, A). DETR (arXiv 2005.12872, A). Objects as Points (arXiv 1904.07850, A). cResFreq (IEEE TGRS 60, 2022, A). Mo, Schniter, Heath (IEEE TSP 66(5), 2018, V in notes). Hu, Sun, Zhang (IEEE JSTSP 2025, arXiv 2502.17473, V in notes). Others verified in the project notes: DeepFreq, NeuPLSE, mpNet, ChainNet, Barthelme & Utschick, Chen et al. (Learning to Stop), HyperLISTA, HyperMIMO, Diskin et al., Bialer et al., LoRD-Net, LDAMP, DPIR, Multipath Matching Pursuit (full entries in `deep_research/unfolded_v2/lit/unfolding_survey.md`).

Not established: no paper compares a learned decoder with compressive NOMP or NOMP-CFAR for multi-path AoA/AoD; no paper unfolds NOMP itself; scenarios 2 and 4 have no project measurement, so their gains are open questions.
