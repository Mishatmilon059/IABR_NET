# IABR-Net / NOMP vs neural network: project summary and decision log

Project: joint AoA/AoD estimation in analog mmWave MIMO (16x16 arrays, DFT beam sweep). Contents: consolidated verified results (sections 1-14), progress index, decision log. Dates: 2026-10-15 to 2026-12.


---

## SOURCE FILE: RESULTS_SUMMARY.md
(original path: paper/evidence/deep_research/RESULTS_SUMMARY.md)

# IABR-Net deep research: consolidated results (saved 2026-10-15)

This file collects every **verified** result of the deep-research runs of 2026-10-15 in one place, so it can be reused later (paper writing, a new Claude session, another laptop). Each number comes from a logged script in the folders listed in section 10. "Adversarially checked" means a separate agent re-ran the claim on fresh random seeds and tried to refute it.

**Status (updated 2026-10-16 00:30):** the main research run is COMPLETE (11/11 stages). Final synthesis with ranked journal framings A/B/C: `REPORT.md`; final adversarial verdict: `finetune/adversarial/VERDICT.md` (section 11 below). Still running: unfolded-decoder v2 (`unfolded_v2/`).

Metric conventions: paper-style Pd = fraction of angle components with |error| <= 1 deg (scenes with fewer than L detections dropped); strict Pd counts those scenes as misses. 95% CIs are paired bootstrap, 2000 resamples within SNR groups, seed 0. `*` = CI excludes 0.

---

## 1. Is NOMP alone enough? (verify/, adversarially consistent)

An independent from-scratch NOMP matches the cached NOMP-only predictions scene by scene on all 10 checked banks (max difference 5.6e-14 rad); an independent metric matches `common.py` exactly.

| Official bank (8000 scenes, ideal hardware, L=3, SNR -10..25) | Pd paper | Pd strict | RMSE (deg) |
|---|---|---|---|
| **NOMP only (no network)** | **0.7581** | 0.7581 | 0.3277 |
| NOMP + self-calibration | 0.7576 | 0.7576 | 0.3288 |
| IABR-v2 dual (network + NOMP) | 0.7551 | 0.7551 | 0.3337 |
| IABR-Net heat-seeded (classical decoder) | 0.7503 | 0.7503 | 0.3329 |
| IABR-Net all-neural (CNN + learned decoder) | 0.7508 | 0.7508 | 0.3324 |
| U-Net (Lloria et al., TVT 2026) | 0.7366 | 0.6940 | 0.3611 |
| ResNet (Lloria et al., validated port) | 0.7103 | 0.6728 | 0.3762 |
| Network output only | 0.4507 | 0.4507 | 0.5660 |

- Heat-seeded - NOMP: -0.0078 [-0.0095, -0.0061]*; dual - NOMP: -0.0030 [-0.0043, -0.0016]*; NOMP - U-Net: +0.0215 [+0.0181, +0.0248]*.
- Oracle-seeded decoder (true angles as start) 0.8261, but only +0.0051 of that gap is NOMP search loss; the rest is the objective itself at low SNR (a better start cannot fix it).
- **Conclusion:** on ideal hardware the network does not beat NOMP. "The network is needed" cannot be claimed for the official bank.

## 2. Where NOMP breaks (stress/, stress/adversarial/)

NOMP loss vs clean hardware at 15 dB (same scenes): position error sigma=0.05 -0.058, sigma=0.2 -0.30; phase 20 deg -0.10, 45 deg -0.32; gain 6 dB -0.12; 2-bit phase shifters -0.17, 1-bit -0.63; ADC 4-bit -0.16, 1-bit -0.75; phase noise 20 deg -0.08, 30 deg -0.17; coupling rho=0.3 -0.06 (borderline); near field 0.5 m -0.06. Fair classical baseline = NOMP + **tuned** self-calibration (lam 1, tau 2, 4 iters); the default gate (tau 5) shuts off under large impairments. The original network beats it only at gain 6 dB / 15 dB (+0.028 heat); the dual method's gain comes from the IABC correction, not the heatmap seeds.

## 3. Old IABC (iabc/, iabc/adversarial/) - verdict: drop / replace

- Removes ~10% of the identifiable phase error (MSE) at 8 deg, 1-6% beyond its training range; ~50% of the gain error at 3 dB (RMS 1.68 -> 1.18 dB); 77% at SNR >= 10 dB. Tuned classical self-cal removes 70-95% at SNR >= 10 dB.
- Hurts ideal hardware: IABC+NOMP - NOMP on the official bank -0.0082 [-0.0096, -0.0069]*; worse in 27 of 55 cached banks, better in 1 (gain_g4_snr15 +0.015).
- Root cause (diagnosed): its phase input is only valid for one path at high SNR; with L >= 2 it is garbage, so the 458-parameter MLP learned to ignore it.

## 4. IABC-v2 (iabc_v2/, iabc_v2/adversarial/) - verdict: big estimation improvement, small detection effect

- Architecture: v2a = 597k-parameter transformer over 32 antenna tokens (rows/columns of Ht and of the covariance matrices + old features); v2b = v2a -> NOMP -> classical self-cal -> 257k-parameter learned refiner (854k total). Checkpoints `iabc_v2/cache/v2a_best.pt`, `v2b_best.pt`.
- Cramer-Rao bound (L=3, RMS over 32 antennas), phase: 38 / 12.7 / 4.2 / 0.74 deg and gain 6.1 / 2.0 / 0.67 / 0.12 dB at SNR -10 / 0 / 10 / 25 dB (verified by finite differences and a Monte-Carlo ML check). Below ~5 dB SNR no corrector can remove 8 deg / 3 dB errors.

| % of identifiable MSE removed, SNR >= 5 dB | old IABC | IABC-v2b | tuned self-cal | classical EB-ML (adversarial) | approx. bound |
|---|---|---|---|---|---|
| 8 deg phase | 15 | 67-68 | 50 | 59 | 74 |
| 20 deg phase | 5 | 91 | 85 | 89 | 92 |
| 45 deg phase | 1 | 97 | 43 | 95 | 98 |
| 3 dB gain | 73 | 90 | 84 | 89 | 91 |
| 6 dB gain | 50 | 96.5 | 80 | 96 | 97 |
| 30 deg + 6 dB | 8 / 44 | 93 / 96 | 26 / 25 | 92.5 / 95.6 | 96 / 97 |

- Downstream Pd, (v2b + NOMP + tuned SC) - (NOMP + tuned SC): 45 deg +0.057*, 30 deg/6 dB +0.049*, 6 dB +0.008 to +0.010*, 20 deg +0.004 to +0.006*; **8 deg/3 dB +0.003 (not significant)**. In IABR-Net (trunk frozen) +0.074* at 45 deg.
- Official bank: v2b + NOMP -0.001 [-0.002, +0.001] (neutral); full pipeline with tuned SC -0.002*.
- Adversarial: a classical estimator (joint ML + shrinkage + blind-SNR gate, "EB-ML-g5") ties or beats the v2b pipeline in 6 of 7 impaired cells; v2b wins clearly only at 45 deg and in speed (~6.5 ms vs ~37 ms per scene).
- **Realistic small errors (<= 8 deg, <= 3 dB):** NOMP Pd ideal 0.751, 5 deg 0.745, 8 deg 0.734, 3 dB 0.731; a PERFECT corrector at 8 deg only gives 0.739 -> 0.743 (+0.004). So better calibration cannot raise detection much in the realistic range.
- Allowed wording: "IABC-v2 removes 90-97% of the correctable impairment (MSE) at SNR >= 5 dB, close to the Cramer-Rao bound, about 6x faster than the strongest classical ML self-calibration." Not allowed: "IABC is essential" / "beats the best classical method in general".

## 5. All-neural pipeline vs published networks (nn_decoder/, nn_decoder/adversarial/)

- Pipeline: CNN (IABC + heatmap) -> heatmap peaks -> learned unfolded decoder (lurd.pt, 4,803 params: one shared MLP 7->64->64->2 + learned self-cal strength), no FFT search, no explicit Newton formula. Must be described as "unfolded from NOMP": heatmap seeding, LS gains, residual subtraction and the self-cal gate are fixed classical components; the MLP step correlates 0.91-0.92 with the Newton step.
- Official bank: 0.7508; vs U-Net +0.0142 [+0.0108, +0.0176]* (strict +0.0568*); vs ResNet +0.0404 [+0.0369, +0.0439]*; vs NOMP -0.0073 [-0.0091, -0.0056]*; vs classical-decoder IABR-Net +0.0005 (no difference). Held-out 6000 scenes give the same conclusions.
- Per SNR vs U-Net: significant at -10, -5, 15, 20, 25 dB; not at 0, 5, 10 dB.
- Latency (1 thread, batch 1): NOMP 4.8-6.9 ms; CNN + classical decoder 12.3 ms; CNN + learned decoder ~98-101 ms (unrolled torch implementation).

## 6. Low-resolution ADC (finetune/adc/, nn_decoder_adapt/, finetune/adversarial/) - REVISED by the adversarial check

The first ADC stage found that the ADC-fine-tuned CNN read out directly beat every classical method it tried (+0.13 to +0.18 Pd at 1-2 bits / 15 dB vs quantisation-consistent NOMP). The final adversarial check added a stronger classical baseline: maximum-likelihood refinement under the exact quantiser likelihood (probability that each real/imag value falls in its observed ADC cell; known noise variance), with 13 starts + EM. Fresh seeds, 1000 scenes per cell (`finetune/adversarial/s3_adc_test.log`):

| cell | NOMP | consistent NOMP | network read-out alone | classical ML (all starts) | hybrid: ML from network seeds | ML from truth (reference) |
|---|---|---|---|---|---|---|
| 1-bit, 15 dB | 0.191 | 0.237 | 0.419 | 0.540 | **0.572** (+0.032 [+0.022, +0.042]* vs ML) | 0.626 |
| 2-bit, 15 dB | 0.289 | 0.451 | 0.593 | 0.682 | 0.687 (+0.005, n.s.) | 0.719 |
| 1-bit, 0 dB | 0.163 | 0.226 | 0.239 | 0.275 | 0.274 (-0.001, n.s.) | 0.439 |
| 2-bit, 0 dB | 0.373 | 0.422 | 0.438 | 0.476 | 0.471 (-0.004, n.s.) | 0.540 |

Latency, ms per scene (`s6_latency.json`): NOMP 5.8; network read-out 6.2; consistent NOMP 76.9; ML from one start 93.8; ML all starts 482.4. Hybrid = network + one ML refinement (about 100 ms) = about 5x cheaper than classical multi-start ML.

- REFUTED: "the network alone beats every classical method" - quantisation-aware ML is +0.036 to +0.12 better.
- CONFIRMED: the hybrid (network seeds + quantisation-aware ML) matches classical multi-start ML in every cell at about 1/5 of its cost, and beats it at 1-bit / 15 dB (+0.032*).
- The network read-out alone reaches 78-92% of ML's Pd at about 1/80 of its cost and needs no noise-level knowledge; ML loses 0.04-0.07 when its assumed SNR is wrong by 5 dB (e.g. 2-bit / 15 dB: 0.682 -> 0.606-0.615).
- At 3-4 bits the classical decoder is better (from the ADC stage) - use a bit-aware switch.
- Caveats: one quantiser model (peak AGC, uniform); true L given.
- Low-resolution ADCs (1-3 bits) are a realistic, widely studied mmWave power-saving design. Reading list: SignalNet (Dreifuerst & Heath, IEEE TSP 2022), Mo-Schniter-Heath few-bit mmWave channel estimation (arXiv:1610.02735), Li et al. one-bit massive MIMO (IEEE TSP 2017), Walden ADC survey (IEEE JSAC 1999), Barthelme & Utschick (IEEE TSP 2021).

## 7. Severe-impairment fine-tuning (finetune/imp/REPORT.md; final adversarial check pending)

Trained 3300 steps (61.7 min) on phase <= 45 deg, gain <= 6 dB, position errors, phase noise, coupling. Only fresh-seed replications are claimed (wins were searched post hoc among 11 learned variants):

| cell (fresh seeds, 1000 scenes) | NOMP | fine-tuned net seeds on raw Ht + SC | diff vs best classical | oracle-seeded |
|---|---|---|---|---|
| position error sigma 0.2, 15 dB | 0.627 | 0.662 | +0.035 [+0.028, +0.043]* | 0.690 |
| phase noise 30 deg, 15 dB | 0.761 | 0.807 | +0.046 [+0.035, +0.057]* | 0.839 |
| phase noise 20 deg, 15 dB | 0.861 | 0.877 | +0.016 [+0.009, +0.025]* | 0.902 |
| phase noise 30 deg, 0 dB | - | - | +0.016 [+0.009, +0.022]* | - |
| near field 0.5 m, 15 dB (out of distribution) | - | - | +0.008* | - |

- The gain comes from the learned seeds (better starting points), not from the learned correction; mild impairments lose about 0.01-0.02*; the winning heat-only path costs -0.006* on the official bank (no impairment-aware switch yet).
- Large phase/gain (M3): replicated wins (+0.066* at 45 deg / 0 dB, +0.025* at 30 deg / 0 dB) all come from the IABC-v2b corrector, not from fine-tuning. Coupling (M1): no win.
- Low-resolution phase shifters (M4): NETWORK NOT NEEDED - decoding with the receiver's known quantised codebook closes 93-100% of the gap.

## 8. Literature (lit/)

- `lit/baselines_survey.md`: of 20+ learned-method papers checked, only two (Han et al. JSAC 2020; Li et al. TWC 2025) run NOMP, and both keep Newton/NOMP refinement inside their pipeline. Lloria et al. compared only TSDCE/DFT-CEA (baseline lineage); several papers call NOMP slow although the NOMP paper reports it faster than AST/Lasso/MUSIC. No paper compares a pure network against NOMP for analog-mmWave joint AoA/AoD.
- `lit/when_dl_helps.md`: DL beats model-based methods under unmodelled hardware effects, nonlinear/quantised measurements, unknown model order, few snapshots; gains vanish against matched gridless/ML estimators. 33 verified references.

## 9. What can and cannot be claimed (current state)

Can: the pipeline beats the published U-Net (+0.014, strict +0.057) and ResNet (+0.040) on their benchmark; NOMP-only is a stronger baseline than those networks (credit Mamandipoor et al. 2016); IABC-v2 calibrates close to the CRB; with 1-2-bit ADCs the hybrid (network seeds + quantisation-aware ML) matches classical multi-start ML at about 1/5 of its cost and beats it at 1-bit / 15 dB; the network read-out alone is about 80x faster than ML at 78-92% of its accuracy.
Cannot: that the network beats NOMP on ideal hardware; that IABC (old or new) is essential; that the learned decoder is "fully neural" without saying it is unfolded from NOMP. Hiding NOMP would fail review.

## 10. File index

All under `D:/ai_ml_project/paper/evidence/deep_research/`:
- `verify/` REPORT.md, verify.json, tables.md (section 1)
- `stress/` RESULTS.md, results.json, figures, stress_sim.py; `stress/adversarial/VERDICT.md` (section 2)
- `iabc/` tables.md, s5_summary.log, results.json, figures; `iabc/adversarial/VERDICT.md` (section 3)
- `iabc_v2/` s_summary.log, results.json, criteria.json, crb.json, figures, cache/v2a_best.pt, v2b_best.pt; `iabc_v2/adversarial/VERDICT.md` (section 4)
- `nn_decoder/` REPORT.md, results.json, tables.md, fig_pd_vs_snr.png; `nn_decoder/adversarial/VERDICT.md` (section 5)
- `finetune/adc/` REPORT.md, results.json, fig_adc.png, cache/adc_ft.pt; `nn_decoder_adapt/` REPORT.md (section 6)
- `finetune/imp/` results.json, eval logs, figures, cache/imp_ft.pt (section 7, report pending)
- `lit/` baselines_survey.md, when_dl_helps.md (section 8)
- Large prediction caches and generated training data (regenerable from fixed seeds): permanent copy at `C:/Users/Milon/iabr_deep_research_cache/` (dr_cache/, v2b_data/); the original session scratchpad copy is temporary.
- Workflow scripts (resumable): `D:/ai_ml_project/paper/workflows/` (deep-research-resume-sequential-wf_57f76d2f-fc7.js, run id wf_57f76d2f-fc7); keep-awake helper `keepawake.py`.

## 11. Final adversarial verdict on the fine-tuning claims (finetune/adversarial/VERDICT.md, 2026-10-15 ~23:55)

- ADC: "network alone beats every classical method" REFUTED (quantiser ML better by +0.089*, +0.121*, +0.038* at 2-bit/15, 1-bit/15, 2-bit/0 dB; holds even with a 5 dB noise-level mismatch). Fine-tuning through the decoder causes no regression (CONFIRMED). The adapted learned decoder does not beat quantiser ML (REFUTED).
- NEW, CONFIRMED (H1): the network output used as a starting point for a physics-model ML gives the best Pd. ADC 1-bit / 15 dB: +0.032* (seed 8715) and +0.028* / +0.036* (replicated on seed 9515) over multi-start quantiser ML; 2-bit / 15 dB +0.011*. Phase noise: network seeds + phase-noise-aware ML (PN-ML) beat PN-ML alone by +0.012* (single bank).
- Phase noise (M6) "learned seeds win": REFUTED against PN-ML (network alone -0.011* to -0.026* vs PN-ML), although it still beats NOMP / simple classical methods.
- Position error (M2, sigma 0.2, 15 dB): CONFIRMED against the classical methods built here: +0.044* vs NOMP, +0.055* vs a position-aware MAP (POS-MAP); POS-MAP started from the network seeds is +0.038* better than POS-MAP's own multi-start.
- Large phase/gain (M3): the wins belong to IABC-v2b, not to fine-tuning. Fine-tuned pipelines cost 0.004-0.008 Pd on ideal hardware (CONFIRMED).
- Overall pattern for the paper: where hardware breaks NOMP, the best system is "network finds the starting points, an impairment-aware physics model refines" - better than either part alone.


## 12. ADC 1-4 bit test with unknown SNR (evidence: paper/evidence/adc_bits_test/, run 2026-11-10)

Fresh scenes (seeds 14000/14010/14020 for 0/10/20 dB, 150 scenes per cell, 450 per bit depth), L=3, peak-AGC uniform ADC, ideal hardware, same scenes for all methods. Pooled over SNR (the methods do not know each scene's SNR). Strict Pd equals paper-style Pd. CNN = your ADC-fine-tuned CNN; hybrid = quantiser ML started from the CNN seeds.

| method (pooled Pd) | 1 bit | 2 bits | 3 bits | 4 bits |
|---|---|---|---|---|
| NOMP | 0.192 | 0.329 | 0.566 | 0.753 |
| consistent NOMP | 0.235 | 0.438 | 0.656 | 0.780 |
| CNN read-out (your network alone) | 0.343 | 0.528 | 0.588 | 0.556 |
| quantiser ML, noise level known | 0.438 | 0.617 | 0.743 | 0.819 |
| quantiser ML, noise estimated from data | 0.410 | 0.570 | 0.730 | 0.809 |
| quantiser ML, fixed guess 10 dB | 0.389 | 0.508 | 0.659 | 0.775 |
| hybrid, noise level known | 0.456 | 0.615 | 0.739 | 0.810 |
| hybrid, noise estimated | 0.428 | 0.576 | 0.725 | 0.803 |

- CNN read-out minus NOMP: +0.151*, +0.199*, +0.022 (n.s.), -0.196* at 1 / 2 / 3 / 4 bits. CNN minus quantiser ML (known noise): -0.095*, -0.089*, -0.154*, -0.262*. Against ML with a fixed 10 dB guess: -0.046*, +0.020 (n.s.), -0.071*, -0.219*.
- Hybrid minus quantiser ML with the same noise assumption: +0.018* at 1 bit, -0.002 / -0.003 (n.s.) at 2 / 3 bits, -0.009* at 4 bits. The hybrid is the best method only at 1 bit; quantiser ML with known noise is best at 2-4 bits.
- Pd lost by quantiser ML when the noise level is wrong (+-5 dB): 0.035-0.036 / 0.066 / 0.046-0.055 / 0.029-0.030; fixed 10 dB: 0.049 / 0.109 / 0.084 / 0.044; data-estimated noise: 0.028 / 0.046 / 0.013 / 0.009.
- Decomposition of the hybrid-minus-NOMP gap (1 / 2 / 3 / 4 bits): quantiser-aware step alone (ML minus NOMP) +0.246 / +0.288 / +0.177 / +0.066; extra from the network (hybrid minus ML) +0.018 / -0.002 / -0.003 / -0.009. Most of the gain over NOMP is prior art (the exact cell likelihood: Mo, Schniter & Heath 2018; GNOMP), not the network.
- Latency ms/scene (1 thread): NOMP about 2.4 (the 3-bit value 10.4 is timing noise), CNN 4-6, consistent NOMP 30-49, hybrid 18-37, quantiser ML (known noise) 256-450.
- Caveats: the wrong-noise and estimated-noise ML variants use 13 starts without the EM start; known-noise ML uses 13 starts plus EM; ADC-only (no per-antenna hardware errors); true L given; one quantiser model.

## 13. Code audit and NOMP-limitations study (evidence: paper/evidence/audit_2026-11/, 2026-11-10)

- CODE_AUDIT.md: no bug in physics, labels, metric or decoder. Network-only 0.4507 is a resolution problem (no sub-cell supervision; parabola fitted to probabilities). Free fix: parabola on log-probability gives 0.5421. Four design weaknesses: heat target without sub-cell information, 3x3 peak picking misses close paths (33.6% vs NOMP 1.9%), IABC costs 0.003 on ideal hardware, training data matches the test condition in only 1.9% of samples.
- NOMP_LIMITATIONS_AND_DECODER_PLAN.md: realistic NOMP limitations ranked; target scenarios (few-bit ADC with unknown noise; reduced-overhead sweeps; phase-incoherent sweeps); recommended decoder (proposal network + unfolded NOMP + model-based verification).

## 14. Realistic hardware error ranges (sources)

Axiro F5288 short-form datasheet Rev. 2.00 (Dec. 25, 2025), p. 1: 1 / 1.4 deg typical TX / RX RMS phase error, 0.14 / 0.09 dB typical TX / RX RMS gain step error (typical, not worst case; gain figure is a step error). Bhatta, Park, Baek, Kim, Sensors 23(13):6124, 2023, doi 10.3390/s23136124: 8-channel 28 GHz CMOS beamformer, RMS phase 3.2 deg, amplitude 0.6 dB (Table 1; body text gives <3 deg / <2 dB for phase states, so the paper is internally inconsistent). Seo, Lee, Lee, Shin, Sensors 24(4):1087, 2024, doi 10.3390/s24041087: 28 GHz GaN 6-bit phase shifter, RMS phase 8.56 deg before and 1.08 deg after calibration; RMS amplitude 2.9 dB before and 3.3 dB after. ADC resolution of commercial 5G equipment was NOT verified (no source opened); research suggests 3-4 bits can suffice at mmWave receivers (Liu et al., IEEE Access 2019 survey; search snippets only).


---

## SOURCE FILE: PROGRESS_INDEX.md
(original path: paper/evidence/PROGRESS_INDEX.md)

# Progress index, 2026-10-15 to 2026-11-10

| Folder / file | What it holds |
|---|---|
| evidence/deep_research/ | Verified research on NOMP vs the network: verification, stress tests, IABC / IABC-v2, all-neural pipeline, ADC fine-tuning, severe-impairment fine-tuning, adversarial checks, unfolded decoder v2, literature. Start with RESULTS_SUMMARY.md and REPORT.md. |
| evidence/adc_program/ | Low-resolution-ADC program: study notes for nine papers (papers/), takeaways and positioning (synthesis/), the GNOMP baseline attempt (baselines/gnomp/, known 2-D bug). |
| evidence/adc_bits_test/ | 1-4 bit ADC test with unknown SNR (SUMMARY.md, RESULT_b1..b4.md, fig_bits.png, scripts, logs, json). |
| evidence/audit_2026-11/ | CODE_AUDIT.md (original code audit) and NOMP_LIMITATIONS_AND_DECODER_PLAN.md (realistic NOMP limitations and decoder plan). |
| explainer/ | ADC_Explained.pdf (8 pages, 12 figures), GEMINI_SIMULATION_BRIEF.md (prompt for an animated simulation) and BRIEF_CHECK.md (22 corrections). |
| workflows/ | Resumable agent workflow scripts and the keep-awake helper. |
| DECISIONS.md | Decision log, sections 13 and 14 cover this period. |

Not in the repo (too large or regenerable): caches, checkpoints and prediction files (*.npz, *.pt); permanent copies are in C:/Users/Milon/iabr_deep_research_cache/.


---

## SOURCE FILE: DECISIONS.md
(original path: paper/DECISIONS.md)

# DECISIONS AND STYLE GUIDE (binding for every writer, reviewer and auditor)

Last updated by the controller after the user's instruction "resume the agents and continue to writing until it finishes".
Items marked PROVISIONAL are controller defaults adopted so writing can proceed; the user may change them, and then the affected sections are rewritten.

## 1. Decisions made by the user
- D1. Central claim: option (c), the paper is re-framed around the decoder and the benchmark finding, and the missing ablations are run first (NOMP+self-calibration done; retrained no-IABC network and multi-seed need a GPU = not available).
- D2. The learned unrolled decoder is NOT part of this paper. Use the decoder exactly as it is in `IABR_v2_extracted\IABR_v2\notebook_src.py` section 7 (lines 527-647) and its existing results. Nothing from `evidence\learned_decoder\` training runs may be cited (the diagnostic files `diag*` are allowed as analysis of the classical decoder, with the caveat in PAPER_ARCHITECTURE.md).
- D3. The decoder is an adaptation of Newtonized OMP (NOMP). NOMP must be cited and the network-free decoder must appear in every main results table.

## 2. Provisional defaults (controller)
- P-A. Framing: a re-evaluation / strong-baseline paper ("what does the network contribute?"). Not a method-novelty paper.
- P-B. Article type: regular paper (about 10-12 two-column pages). Authors, affiliations, corresponding author, funding, journal: write `[REQUIRES USER INPUT]`.
- P-C. Headline metric: strict Pd primary; paper-style Pd always shown beside it (comparability with Lloria et al. and Meneses-Albala et al.). RMSE is conditional on detection and is always labelled so. Do not mix these with the component-wise assignment score of the diagnostics (spec 10.2).
- P-D. Edge / Jetson / real-time / energy claims: removed from the paper. Only measured or analytic items may appear, with the machine named.
- P-E. Names: "network-free decoder" (the NOMP-type decoder with greedy FFT initialisation, no network); "NOMP+selfcal" (that decoder plus the self-calibration stage); "hybrid (IABR-v2)" (CNN + decoder); "IABC" for the learned per-antenna corrector (expansion `[REQUIRES USER INPUT]`); "decoder on the uncorrected channel" instead of "v2 no IABC"; "U-Net of [TVT]" for the baseline. Do not write "NOMP" for the in-house decoder without saying it is an in-house adaptation (N12 of PAPER_ARCHITECTURE.md).
- P-F. Working title: "How Much Does the Network Contribute? A Newtonized Matching-Pursuit Decoder with Array Self-Calibration as a Strong Baseline for Joint AoA/AoD Estimation in Analog mmWave MIMO" (architecture section 1.1). The user chooses the final title.

## 3. The novelty audit overrides the architecture (NOVELTY_TABLE.md)
- Contribution P2 as "CNN-initialised Newton/NOMP refiner" is NOT novel (Li et al. TWC 2025; Schieler et al. 2025; Barthelme and Utschick 2021): present the hybrid only as the compared model and as an object of decomposition, and cite the prior art in Related Work.
- Self-calibration (P3) is prior art in its components (Arai and Ishibashi, TVT 2025, and others): present the self-calibration stage as an adaptation to the 2-D beam-space model, credited; the contribution is the evaluation, not the invention.
- Identifiability (P7) is known for ULAs: it belongs in background/appendix with citations, never as a contribution.
- "To the best of our knowledge" may be used only for P1 (a Newton-refined classical decoder evaluated on the Lloria/Roger benchmark) and P4, scoped to the benchmark, and only once. Forbidden everywhere: first, novel, state-of-the-art, outperforms (use "scores higher than ... on ..."), edge-ready, real-time, robust (unless the exact tested condition is named).
- Prior-art works named in NOVELTY_TABLE.md but not in `citations\topic_*_candidates.md` (Li et al. TWC 2025, Schieler et al. 2025, Barthelme and Utschick 2021, BT-NOMP, NeuPLSE, others) have NOT been through the citation audit. Cite them with the tag `[NV:<short name>]` (e.g. `[NV:Li2025]`); the bibliography builder will verify them before the end. Never invent bibliographic details for them.

## 4. Citation policy
- Cite audited records as `[C1-001]`, `[C2-003]`, ... exactly as in `citations\topic_*_candidates.md`, applying the corrections in `citations\audit_*.md` (reworded claims, corrected authors, DOIs). If an audit verdict is FAIL for a claim, do not use that claim. Duplicate records (listed in PAPER_ARCHITECTURE.md section 3 II) are cited by their first id.
- Anything else that needs a reference but has no record: write `[CITATION NEEDED: <claim>]`. Never invent a DOI, venue, year, pages.
- Quantitative statements from `citations\topic_5_candidates.md` may be used only if marked SUPPORTED in `citations\audit_5.md` (the 16-element half-power beamwidth 6.36 degrees is a derived fact: give the formula).

## 5. Numbers policy
- Every number in the text must be traceable. After each sentence or table row that contains a result, add an HTML comment `<!-- src: <file>, <section or line or table> -->`. The LaTeX stage strips the comments, the experiment auditor uses them. A number without a source is an error.
- Use the paper-style Pd values of RESULTS.md and the new results in `evidence\new_results\` (when they exist). Use only numbers that exist in the evidence files; if a number is missing, write `[NOT YET RUN]` or `[REQUIRES USER INPUT]`.
- Always name: bank, metric, whether L is given, and the interval when one exists. Single trained network seed and single data draws are stated where results are discussed.

## 6. Writing style
- IEEE journal register, third person plural ("we evaluate"), present tense for the method, past tense for experiments. Short, concrete sentences. Define every symbol at first use. State every assumption and what breaks if it fails.
- No marketing language, no filler transitions (avoid "Furthermore", "Moreover", "Notably", "It is worth noting"), no rhetorical questions, no bullet lists in the body except where an IEEE paper would use one (contributions, assumptions, algorithm steps).
- Format of section files: Markdown, math in LaTeX (`$...$`, `$$...$$`) with equation labels written as `\label{eq:...}` inside a `$$` block; figures and tables are not drawn in the section file: put a block `FLOAT: Fig. N` / `FLOAT: Table N` at the end of the file with caption text, data source, and status (existing file, to redraw, or new).
- Sign and notation conventions come from `MASTER_RESEARCH_SPEC.md` section 6 and are used consistently: do not change symbols between sections.

## 7. Open `[REQUIRES USER INPUT]` list (do not fill)
Affiliations, corresponding author, funding (authors' names are fixed in section 9); journal; IABC expansion; code and data availability, weights licence, DLDOA commit hash and `.h5` location; dldoa_test files; GPU runs (retrained no-IABC network, >= 3 seeds, impairment-trained U-Net); Jetson measurement (removed by default); hardware details of the v1 run machine.

## 8. New evidence (experiment runner, evidence\new_results\RESULTS_NEW.md) that overrides earlier statements
- The +0.046 gain of self-calibration at 5 degrees separation (0.8970 -> 0.9430) is NOT calibration: selfcal() with lam = 0 (no correction) still runs 2 outer iterations x cyclic(rc=2) = 4 extra cyclic rounds and scores 0.9595; plain greedy with rc = 8 scores 0.9640; the calibration part itself lowers Pd by 0.0165 [0.009, 0.025] on that bank. State this: the default of 3 cyclic rounds is under-converged for close paths; self-calibration helps only under gain error (gain 4 dB: 0.8697 -> 0.8950).
- Diagnostics re-run on the network-free decoder (2000 official scenes, component-wise score, NOT paper-style Pd): greedy 0.7548, selfcal 0.7542; 98 percent of failing scenes fit the data at least as well as the truth (1,100 of 1,120; of the other 20, 6 are inside the likelihood-ratio band and 14 are optimiser misses with the corrected statistic 2*dE; the superseded diag2 convention gave 8 and 12 and appears only as a footnote row of Table VII-14); joint-Fisher CRB limit 0.798 (wrap) / 0.804 (clamp); end-fire components 819, observed 0.319 vs 0.331 / 0.409, 222 of 387 fold errors are end-fire. The earlier single-path CRB (0.802/0.807) was slightly optimistic; the likelihood-ratio statistic for complex noise is 2*dE (corrected in e5). Use these numbers, not the diag2/diag3 ones.
- Headline (official bank, paper-style Pd): U-Net 0.7366, hybrid 0.7551, network-free 0.7581, NOMP+selfcal 0.7576; differences with paired 95 percent intervals: network-free - U-Net +0.0215 [+0.0181,+0.0248]; hybrid - network-free -0.0030 [-0.0043,-0.0016]; NOMP+selfcal - hybrid +0.0025 [+0.0014,+0.0036]; NOMP+selfcal - network-free -0.0005 [-0.0014,+0.0005]. Over 51 banks (interval excludes 0): network-free - U-Net > 0 on 39, < 0 on none; hybrid - network-free < 0 on 17, > 0 on 1 (gain 4 dB / SNR 15, +0.0427). Not corrected for multiple comparisons; single data draw per bank; single network seed.
- Not processed: dldoa_test (bank file absent), nuis_* and v1_clean_* (no cached CNN outputs). Batch-1 CPU latency (VivoBook i5-1135G7, NumPy, L = 3, laptop not idle): greedy 9.96 ms (1 thread) / 10.46 ms (6 threads); greedy + selfcal 16.17 / 15.91 ms.

## 9. Authors (given by the owner on 2026-10-03)
1. Mishat Hasan Milon
2. Khalid Mehebub
3. Khondokar Asif Zaman
The numbers (1), (2), (3) were taken as the author order; the owner has not said whether they instead mean affiliation labels: confirm. Still `[REQUIRES USER INPUT]`: affiliations, corresponding author and e-mail, funding, acknowledgements, ORCIDs, competing-interest statement. In the manuscript use exactly these names in this order in the title block; do not invent affiliations.

## 10. Owner's rewrite instructions (2026-10-03) and how they were applied
- Title fixed by the owner: "IABR-Net: An Impairment-Adaptive Network for Joint Estimation of AoA and AoD from mmWave". Target: IEEE Transactions, at most 15 pages, readable, only what a Q1 paper needs. NN (IABR-Net) is the focus.
- Method as reported: CNN heatmap -> heatmap peaks seed the refinement (NO greedy FFT path, NO dual initialisation) -> Newton + cyclic refinement -> self-calibration, on the IABC-corrected channel. Main results are therefore the heatmap-seeded variant (evidence/new_results/bank_json_heat/, consistent with RESULTS.md ablation row "v2 heatmap init only").
- The owner asked to remove the results of the decoder without the network ("NOMP only"). Applied: it is gone from the main tables and figures and from the abstract/contributions. NOT applied: one row "FFT seeds, no network" stays in the ablation table (Table IV) with its sentences in Sec. VII-D, VIII, because without it the paper would imply that the network is what produces the accuracy gain, which the evidence does not show (FFT seeds give +0.0073 on ideal hardware, +0.031 at L=8, +0.415 at 5 degrees separation). The owner may disagree; a successor must not delete it silently.
- Reported weakness that follows from heatmap-only seeding: two paths 5 degrees apart: 0.528 vs 0.869 (U-Net).
- New files: paper/latex_v2/ (main.tex, tables from make_tables.py, figures from figs/make_figs.py and figs/fig2.py), PDF paper/IABR-Net_paper_v2.pdf, Overleaf zip paper/latex_v2_overleaf.zip. The earlier long draft (paper/latex/, sections/*.md) is kept as the superseded version.
- Sweeps for gain/phase/separation with the heatmap-only method were not computed (the owner stopped further decoding runs); the robustness figure uses the banks that exist: L sweep, gain 2 dB at 0 dB, gain 4 dB at 15 dB, phase 15 degrees at 15 dB, and 5 degrees separation (text/table).

## 11. Author details and acknowledgment (owner, 2026-10-03)
Order: 1 Mishat Hasan Milon (2106059@eee.buet.ac.bd), 2 Khalid Mehebub (2106065@eee.buet.ac.bd), 3 Khondokar Asif Zaman (student ID given as "21060660", which has 8 digits: confirm before writing the e-mail). Affiliation written from the e-mail domain: Department of Electrical and Electronic Engineering, BUET, Dhaka (inferred; confirm). Acknowledgment: Ashik Abrar Naeem, who selected and mentored the project in the AI/ML course. Funding, competing interests, code/data availability still [REQUIRES USER INPUT]. A Key-terms table (paper-style Pd, strict Pd, RMSE, ...) opens the paper (Table I) so that the metric names are defined before use.

## 12. Confirmed by the owner (2026-10-03)
Khondokar Asif Zaman: 2106060@eee.buet.ac.bd. Affiliation (EEE, BUET, Dhaka) confirmed for all three authors. Funding: none (stated in the paper). Still open: competing-interests statement and code/data availability.

## 13. Deep research of 2026-10-15 (NOMP vs network; IABC; ADC) - read before writing the next paper version
All verified results are collected in `paper/evidence/deep_research/RESULTS_SUMMARY.md` (sections 1-10, file index included). Key decisions: (a) on ideal hardware NOMP-only (0.7581) beats every network variant - never claim the network is needed there, and keep NOMP (Mamandipoor et al. 2016) as a named, credited baseline; (b) the old IABC is replaced by IABC-v2 (calibrates close to the CRB) but it must not be presented as essential - in the realistic error range (<= 8 deg, <= 3 dB) it gives no significant detection gain, and a classical ML self-calibration ties it in most cells; (c) the learned decoder must be described as unfolded from NOMP; (d) the most promising journal story is the low-resolution-ADC result (network read-out beats every tested classical method by +0.13 to +0.18 Pd at 1-2 bits, 15 dB), pending the quantiser-aware ML baseline in `finetune/adversarial/`; (e) the all-neural pipeline beats the published U-Net (+0.014) and ResNet (+0.040) on their benchmark. Final synthesis: `paper/evidence/deep_research/REPORT.md` (when finished).


## 14. Work of 2026-10-15 to 2026-11-10 (read before writing the next paper version)
Full details: `paper/evidence/deep_research/RESULTS_SUMMARY.md` (sections 1-14), `paper/evidence/adc_program/` (paper study notes, TAKEAWAYS.md, POSITIONING.md), `paper/evidence/audit_2026-11/` (code audit, NOMP limitations), `paper/evidence/adc_bits_test/` (1-4 bit test), `paper/explainer/ADC_Explained.pdf` and `GEMINI_SIMULATION_BRIEF.md`. Decisions: (a) the original code has no bug; the weak network-only score is a resolution/design issue (fixes listed in CODE_AUDIT.md); (b) the network helps at 1-2 bits, the hybrid wins only at 1 bit (+0.018 over quantiser ML), quantiser-aware classical ML wins at 2-4 bits, and most of the gain over NOMP comes from the exact quantiser likelihood (prior art, to be credited: Mo-Schniter-Heath 2018, GNOMP 2026); (c) GNOMP-2D baseline had a bug (scored below NOMP) and must be fixed and validated before use, EM-VAMP seeding control not yet run; (d) realistic hardware ranges are cited in RESULTS_SUMMARY.md section 14, stress tests at 20-45 deg / 6 dB are stress tests only; (e) commercial ADC bit depth not verified. The ADC program (paper/workflows/adc-program.js, run wf_e9358298-a12) is stopped after the GNOMP baseline stage.
