# ADC papers: takeaways, positioning and baselines to beat

One plain-English takeaway per paper, the big picture of low-resolution-ADC estimation, glossary, positioning matrix, mandatory baselines and corrections.


---

## SOURCE FILE: TAKEAWAYS.md
(original path: paper/evidence/adc_program/synthesis/TAKEAWAYS.md)

# Low-resolution-ADC angle estimation: takeaways for the project

Prepared 2026-10-16 for the project owner. Built only from the nine study notes in `D:/ai_ml_project/paper/evidence/adc_program/papers/` (foundations, gnomp, mo2018, lordnet, signalnet, onebit_unrolled, valse_ep, bussgang_power, sweep). Each paper claim below is as checked in its note. Project numbers are as recorded in `RESULTS_SUMMARY.md` through those notes; nothing was re-run for this document.

Conventions. "Quote" is copied from the study note, which marks it as verbatim with its location; re-check the wording against the PDF before it goes on a slide. Status tags: FULL = full text read; PARTIAL = summary or partial read; ABSTRACT = abstract only; FIG = result only in plots (read by eye, not a table value).

Symbols used below: our problem is a 16x16 beam-domain matrix Y = W^H H F + Z with two angles (AoA, AoD) per path, L = 3 paths, b-bit mid-rise quantiser on Re and Im, per-scene peak AGC. "Pd" is paper-style Pd (1 degree per angle after Hungarian matching) unless stated.

---

## Part 1. One takeaway per paper

### A. Classical decoders (the baselines)

**1. NOMP: Mamandipoor, Ramasamy, Madhow, IEEE TSP 64(19), 2016 (arXiv 1509.01942). Status: FULL.**
- *Problem.* Find the frequencies and complex gains of a few sinusoids in N noisy samples, without a fixed grid.
- *Idea.* FFT grid search for the next tone, Newton refinement off the grid, then re-polish all earlier tones together ("cyclic refinement"). Stop when the residual looks like noise.
- *Result (their 1-D, Gaussian setting).* Faster than AST, Lasso, NLasso and MUSIC in all four scenarios. The one exception is DOMP, which is faster but much less accurate. Accuracy approaches the CRB for well-separated tones.
- *Why it matters to us.* This is our classical decoder, extended to 2-D (16x16 outer-product atoms, 2x2 Newton step). On ideal hardware it is the strongest baseline we have: Pd 0.7581 on the official 8000-scene bank, ahead of the U-Net (0.7366) and ResNet (0.7103) of Lloria et al. Under 1-bit ADCs it collapses (1-bit, 15 dB: Pd 0.191) because its Gaussian likelihood is wrong, not because its search fails.
- *Quote.* "NOMP is faster than all of the other methods in all four Scenarios" (Sec. VI-B, p. 12). Keep the DOMP exception attached to it.
- *Limits.* 1-D only; Gaussian, unquantised noise; the Theorem bound is vacuous at the oversampling used (gamma = 4).

**2. NOMP-CFAR: Xu, Zhu, Fang, Zhang, Xu, IEEE TAES 59(5), 2023 (arXiv 2210.10302). Status: FULL (Xplore volume, issue and pages UNVERIFIED).**
- *Problem.* NOMP's stop rule needs the noise level, which drifts in real radars. The number of targets is unknown.
- *Idea.* Estimate the noise from reference cells around each peak (cell-averaging CFAR). Start with a generous candidate set, then prune or add one candidate at a time.
- *Result.* Keeps the false-alarm rate near nominal when the noise level varies. Costs about 1 dB of SNR. The 1 dB is quoted at P_D 0.8, 0.76 and 0.75 in three places, and the initialisation-gain text does not match its own numbers (2 dB, not 1).
- *Why it matters to us.* It is the reference blind-order method. We have not run it; our blind CFAR and MDL are simpler relatives. Our unquantised M7 check (L ~ U{1..8}) gives P(L_hat = L) = 0.890 at 15 dB and 0.491 at 0 dB for oracle-sigma CFAR, and 0.933 / 0.457 for blind CFAR. Nothing has been run under quantisation.
- *Quote.* "the noise variance is unknown and can often be variable" (Sec. III-A, PDF p. 5).
- *Limits.* Its Gaussian reference-cell assumption fails at 1 bit, where the noise level is not identifiable.

**3. GNOMP: Zhu, Zhang, Zhang, Fang, Qu, IEEE TAES 62, pp. 3933-3951, 2026 (arXiv 2307.00491; published IEEE text read 2026-10-16). Status: FULL (published); arXiv v4 read as PDF.**
- *Problem.* Line spectra from few-bit samples (uniform B-bit quantiser, open outer cells). Estimate the number, frequencies and amplitudes.
- *Idea.* Use the exact cell likelihood (probit cell probabilities), which is the same objective as our quantiser ML. Detect with a Rao (score) test computed by one FFT on pseudo-measurements, with a fixed CFAR threshold (our check: tau = 20.29 for N = 256, P_FA = 0.01). Refine with Newton steps and cyclic re-polishing.
- *Result.* Their theory gives a quantisation SNR loss of 4.8 / 2.3 / 1 dB at 1 / 2 / 3 bits for one scenario (N = 1024, a 6 dB interferer at pi/2). Our reproduction matches the theory within 0.05 dB. The measured losses match within 0.1 dB, except one 1-bit case (5.35 vs 4.8 dB). Under our peak AGC, the median weak-path loss is about 2 dB at 1-3 bits. GNOMP is faster than the ANM method they compare with (0.056 s vs 13.78 s per scene, N = 128, 1-D simulation). The unknown-noise variant costs 3.6x in simulation and 5.7-7.5x on real data, but its algorithm is not described.
- *Why it matters to us.* It is the baseline a reviewer will ask for, and it has not been run. Our likelihood is the same as GNOMP's; our search is heavier (LM from 13 starts plus EM). Consistent NOMP is not GNOMP. Some of our unfolded-v2 files call the design "GNOMP-style"; that is wrong and should be corrected.
- *Quote.* "the noise variance must be estimated in real time from the data" (Sec. IV, after Algorithm 1). The paper's exception is 1 bit.
- *Limits.* 1-D only. The 2-D extension is ours and must be credited as such. The 4.8/2.3/0.9 dB numbers belong to one scenario, not to a per-bit rule.

**4. GAMP: Rangan, ISIT 2011; full version arXiv 1010.5141 v2. Status: FULL (arXiv v2); ISIT pages and city UNVERIFIED.**
- *Problem.* Estimate a sparse x from y = Q(A x + w) for any separable output channel.
- *Idea.* Alternate a linear step (multiply by A and A^T, with an Onsager correction) and two scalar denoisers, one for the prior and one for the output channel. State evolution predicts the error for large i.i.d. Gaussian A.
- *Result.* In one simulation (Bernoulli-Gaussian prior, 500 x 1000, sigmoid output), modelling the nonlinearity gains more than 11 dB over a linearised model. State evolution predicts the simulated error within 0.2 dB (linearised) and 0.4 dB (nonlinear).
- *Why it matters to us.* It is the engine of the Mo-Schniter-Heath few-bit baseline. Its output step for our 1-bit cells equals the cell-likelihood score (checked to 3e-10). Guarantees hold only for i.i.d. Gaussian A, and our DFT beamspace is structured.
- *Quote.* "virtually no difference" (Sec. VII, p. 12), about Algorithms 1 and 2 in simulations the paper does not report.
- *Limits.* One small example, no quantiser, no confidence intervals.

**5. Algorithm unrolling: Monga, Li, Eldar, IEEE SPM 38(2), 2021 (arXiv 1912.10557). Status: FULL (review; no experiments of its own).**
- *Problem.* None; this is a review of the "unfold an iterative algorithm into a trained network" recipe.
- *Idea.* Each iteration becomes a layer. Step sizes, thresholds or matrices become trainable. Layer-specific or shared weights are both possible. A "drop-in" variant replaces one step with a network.
- *Result.* The review reports LISTA is about 20x faster than accelerated ISTA. Its text and Table II disagree in three places (for example CORONA "more than 50x" vs 3.0x in the table). Those numbers are second-hand.
- *Why it matters to us.* It defines "unfolded from NOMP". Our null validation result is typical: learned parts mostly buy speed, not accuracy. Our best ADC system (a CNN seed followed by an unchanged quantiser ML) is the drop-in category, not unrolling.
- *Quote.* "does not exhibit superior performance over ISTA, not even under particular scenarios" (LISTA box, p. 21).

### B. Few-bit classical and Bayesian estimators

**6. Mo, Schniter, Heath, IEEE TSP 66(5), 2018 (arXiv 1610.02735). Status: FULL (arXiv v4, 14 pages); published IEEE text UNVERIFIED.**
- *Problem.* Broadband mmWave channel estimation with few-bit ADCs in a fully digital 64x64 array with 16 delay taps and 1024-5120 training symbols.
- *Idea.* Noisy quantised compressed sensing with the exact cell likelihood. Inference by EM-BG/GM-GAMP or EM-VAMP. Zadoff-Chu pilots make every operator an FFT, so A never has to be stored.
- *Result.* NMSE only, over 100 channel realisations. Plot readings (about +-0.5 dB): the 1-bit penalty is about 2.5 dB at 0 dB SNR and about 10 dB at 15 dB. EM-VAMP converges in about 3 iterations, GAMP in about 8, QIHT in about 35.
- *Why it matters to us.* It is a standard few-bit baseline with exact likelihood, and it has not been run here. Its likelihood is prior art. Our claims must be about seeding, speed or robustness. Our structure check: on the 16x16 DFT grid, A is unitary with one nonzero per column, so on-grid EM-VAMP splits into 256 scalar problems. Even with no noise, snapping to the 16-point grid puts only 17.8% of angle components within 1 degree (68.8% at 4x oversampling, 85.5% at 8x).
- *Quote.* "perform comparably to infinite-bit ADCs at low SNR" (Abstract, p. 1). This is a claim about NMSE, not angle accuracy.
- *Limits.* No angle or off-grid metric. Algorithm 2 line 18 prints the ratio inverted (we use Nx/Ny, checked numerically). Noise variance is assumed known.

**7. Li, Tao, Seco-Granados, Mezghani, Swindlehurst, Liu, IEEE TSP 65(15), 2017 (arXiv 1609.07427). Status: FULL (arXiv v3).**
- *Problem.* One-bit channel estimation for a massive MIMO uplink (Rayleigh channel).
- *Idea.* Bussgang decomposition: the one-bit quantiser is a gain sqrt(2/pi) plus a distortion uncorrelated with the input. Apply LMMSE to the linearised output (BLMMSE).
- *Result.* Error floor 1 - 2/pi = -4.40 dB as SNR grows (their eq. 18, tau = K). Their Fig. 2 curve is about -7.1 dB at 10-20 dB (plot reading). Our reproduction gives about -7.9 dB. The pilot columns they used are not stated, and that choice moves the floor by up to about 4 dB.
- *Why it matters to us.* Our test (sparse beamspace, L = 3, Pd metric): BLMMSE followed by NOMP is worse than raw NOMP in all four cells. At 1 bit, 0 dB: raw NOMP 0.161 vs empirical LMMSE 0.053 (difference -0.108, CI [-0.119, -0.098]). The Gaussian assumption fails for our beamspace (per-beam gain ratio 0.38 vs 1.00 for a Gaussian surrogate). Do not feed a Bussgang-linearised estimate to the network.
- *Quote.* "One-bit ADCs do not require automatic gain control and linear amplifiers." (Sec. I, p. 1). Our model does use peak AGC, so this does not carry over.
- *Limits.* The distortion is uncorrelated with the signal but not independent of it. Its power is 0.743 when |y| < 0.3 and 0.506 when |y| > 1.5 (our check).

**8. Walden, "Analog-to-digital converter survey and analysis," IEEE JSAC 17(4), 1999. Status: FULL (survey).**
- *Problem.* Power cost of converters versus resolution and sampling rate.
- *Idea.* A figure of merit F = 2^SNRbits f_s / P (eq. 4). Survey data give a mean F of about 7.9e10.
- *Result.* Resolution falls by about 1 bit for every doubling of the sampling rate. The "power grows exponentially with bits" claim in Li and Mo is only a comparator count (2^N - 1) at fixed F and f_s; Walden does not state a power law.
- *Why it matters to us.* Motivation only. We do not measure ADC power. Its data period is UNVERIFIED.
- *Quote.* "resolution falls off by 1 bit for every doubling of the sampling rate" (Abstract, p. 539).

**9. Mo and Heath, IEEE TSP 63(20), 2015 (arXiv 1410.7353). Status: FULL. Not an estimator. Do not confuse with item 6.**
- *Problem.* Capacity of one-bit MIMO with transmitter CSI.
- *Idea.* Capacity bounds for one-bit outputs, including mmWave with L paths: log2 K(Nr, L) is an upper bound on the capacity.
- *Result.* One-bit low-SNR power loss of 10 log10(pi/2) = 1.96 dB (their eq. 10). The mmWave rates converge to log2 K(4, L) only above 60 dB.
- *Why it matters to us.* Background for the 1.96 dB minimum loss. It is a capacity result with perfect CSI and says nothing about angle recovery.
- *Quote.* "the power consumption grows exponentially with the resolution" (Sec. I, p. 1), citing Walden.

### C. Learned and unrolled one-bit or few-bit estimators

**10. LoRD-Net: Khobahi, Shlezinger, Soltanalian, Eldar, IEEE TSP 69, 2021 (arXiv 2102.02993, v1 only). Status: FULL (arXiv v1); journal text UNVERIFIED.**
- *Problem.* Detect BPSK symbols from one-bit observations of an unknown, pilot-learned channel (128 x 16 in the main test).
- *Idea.* Unfold the relaxed one-bit ML gradient over 30 layers with positive semi-definite diagonal preconditioners. Stage 1 learns a surrogate channel H (not the true one), with fixed steps. Stage 2 learns the steps with H frozen. About 2,500 trainable parameters, against more than 8 x 10^5 for DeepSIC.
- *Result (figures, digitised).* Against nML (given the true channel), LoRD-Net is much better at 8 dB: 6.07e-4 vs 1.04e-2 for the paper's nML. Our faithful nML gives 7.48e-4 at 8 dB, so the paper's nML baseline looks weak (cause UNVERIFIED). In our re-implementation, plain gradient ascent with the true H beats LoRD-Net's Stage-2 network on all 12 of 12 channels. A learned step on the true model explains about 10x of the reported gap to nML.
- *Why it matters to us.* Its useful ideas are a learned objective (surrogate noise or selection score), staged training, and a PSD preconditioner. It is not a baseline as published: one-bit, BPSK, one fixed channel per training set, and no usable code (the linked repo has only a README and licence).
- *Quote.* "the alternative channel learned by LoRD-Net is in general not the true channel." (Sec. I, p. 2).

**11. SignalNet: Dreifuerst and Heath, IEEE TSP 70, 2022 (arXiv 2106.05490 v2). Status: FULL (arXiv v2); published text UNVERIFIED; code not released.**
- *Problem.* Count and estimate the 1-D sinusoids (amplitude, frequency, phase) from 1- or 3-bit samples, N = 64.
- *Idea.* A CNN detector (softmax over m = 1..5) plus a successive estimator: each block estimates one tone, rebuilds it, subtracts it, and passes the residual on. Loss normalised by a "learning threshold" (the error of the best constant predictor).
- *Result.* Digitised (medium confidence): beats FFT/periodogram and AIC/MDL at 3 bits, but at -20 and -15 dB the 3-bit Chamfer result is worse than the classical baselines. At 1 bit the detector never beats the threshold. The paper's frequency thresholds (Eq. 45) look wrong: our Monte Carlo gives -22.8 to -20.0 dB, not -18.1 to -15.7 dB. With those values the "universal" improvement claim fails at low SNR.
- *Why it matters to us.* The learning-threshold idea is a sanity check, and our blind floor (Pd 0.012-0.021 on our geometry) is far below our results (8-30x). That passes easily and proves little. The paper's own remedy is label-shuffle and noise-input controls, which we have not run.
- *Quote.* "our algorithm is always able to surpass the threshold for three-bit data." (Abstract, p. 1).
- *Limits.* Its 1-bit amplitude curves are unexplained (digitised, UNVERIFIED). The detection threshold of 1.67 cannot be reached by any integer output (best integer 1.74).

**12. Hu, Sun, Zhang, "Model-based learning for DOA estimation with one-bit single-snapshot sparse arrays," IEEE JSTSP 19(6), 2025 (arXiv 2502.17473). Status: FULL (published text plus figures).**
- *Problem.* 1-D DOA from one-bit single-snapshot data on sparse linear arrays (18 and 10 elements), 2-3 sources.
- *Idea.* SBRI: sparse-Bayes MAP with a probit likelihood, solved by MM/IRLS, with a Taylor gap for off-grid targets. SBRI-X: a logistic likelihood with shape parameters (a, b). SBRI-Net and SBRI-X-Net unroll these loops, replacing the matrix inverse with small 1-D CNNs and the gap update with FC layers. The slope b is learned; a is fixed at 1.
- *Result (figure readings, no table).* On-grid, 18 elements, 0 dB: SBRI-X-Net 0.70 vs SBRI-X 0.71; SBRI-Net 0.56 vs SBRI 0.30. Off-grid, 3 targets, 0 dB, 10 elements: 0.56 and 0.57 vs 0.245 and 0.065 for the parents. Tests go upward only (35-50 dB). Nothing is tested below 0 dB.
- *Why it matters to us.* It is the closest one-bit learned comparator and should be implemented on our 2-D dictionary. Its probit likelihood is our 1-bit cell likelihood. Its learned b = 0.19 is confounded with the amplitude scale (our check L), so it is not a noise estimate. Its MM majoriser holds only for a = 1, and its RIP assumption fails for its own dictionaries.
- *Quote.* "SBRI-X-Net achieves comparable RMSE to SBRI-X at SNRs from 0 dB to 15 dB" (Sec. V-A, p. 921).
- *Limits.* The RMSE axes conflict with the paper's own 2-degree threshold (use the ordering only). Fig. 6(d) and 6(f) disagree at (a, b) = (1, 1). No code.

**13. VALSE-EP: Zhu, Zhang, Meng, China Communications 18(10), 2021 (arXiv 1811.05680 v3 draft). Status: FULL (arXiv draft); journal pages and DOI UNVERIFIED.**
- *Problem.* Gridless line-spectral estimation from quantised samples, 1-D.
- *Idea.* Expectation propagation turns each quantiser cell into a Gaussian pseudo-measurement with its own variance. VALSE (variational Bayes) runs on that pseudo-model. Noise variance is learned by an approximate EM rule. Model order comes from a greedy evidence search.
- *Result.* Plots only (no table, no NMSE number). Claimed "near CRB". Comparators are only VALSE with an AQNM input and unquantised VALSE. No NOMP, ML, atomic-norm or grid method is compared.
- *Why it matters to us.* Not usable as a baseline: 1-D, and the beam-domain Y is not a Vandermonde sum (checked for one 16-point DFT codebook). The idea of per-measurement pseudo-noise and learned noise is a design input. The DOI that the sweep note gives (10.23919/JCC.2021.10.005) is not confirmed by any source the valse_ep note opened; do not cite it.
- *Quote.* "Since diagonal EP performs better than scalar EP" (Sec. IV, p. 9).

**14. Hu, Sun, Zhang, off-grid one-bit DOA precursor, Asilomar 2024 (arXiv 2412.10976). Status: FULL (text); results FIG.**
- *Problem.* 1-D off-grid one-bit DOA, sparse linear arrays (18 and 10 elements), 2 targets.
- *Idea.* Unrolled sparse-Bayes with two blocks: fixed-grid refinement, then amplitude and gap updates. Training is two stages (MSE plus BCE in stage 2).
- *Result.* FIG only. Baselines OGIR and CNN-DNN.
- *Why it matters to us.* A precursor to item 12. Weaker baselines; cite it, do not treat its numbers as ours.
- *Quote.* "the proposed approach outperforms state-of-the-art methods across a range of SNR scenarios" (Conclusion).

**15. TransMUSIC: Ji, Mao, Xi, Chen, arXiv 2309.08174 v2 (ICASSP 2024 record UNVERIFIED). Status: FULL (text); results FIG.**
- *Problem.* 1-D DOA with one-bit complex sign, ULA with M = 8, L = 200 snapshots.
- *Idea.* A Transformer denoises snapshot tokens, a MUSIC-type spectrum is computed from the estimated noise subspace, a learned peak finder gives gridless DOA, and a small network estimates the source count.
- *Result.* FIG only. The paper claims one-bit TransMUSIC beats unquantised MUSIC and other unquantised methods.
- *Why it matters to us.* Its comparators are unquantised. It needs many snapshots, and our data has one. It cannot be run as published on our problem. Cite only.
- *Quote.* "surpasses the classic MUSIC algorithm and other counterparts that rely on unquantized data" (Conclusion).

**16. Yeganegi, Eamaz, Esmaeilbeig, Soltanalian, arXiv 2405.09712 (SAM 2024 per index). Status: FULL (text, partly garbled); results FIG.**
- *Problem.* 1-D DOA from one-bit data.
- *Idea.* Uniform dither on the complex samples, then a sample covariance of the dithered data, then LISTA recovers the sparse source vector.
- *Result.* FIG only, against MUSIC.
- *Why it matters to us.* Shows that LISTA can converge on dithered one-bit covariance data. Our pipeline has no dither, so that route needs a hardware change. Parameter values in the cached text are garbled and UNVERIFIED.
- *Quote.* "LISTA converges even under coarse quantization of high-resolution measurements" (Fig. 2 caption, per the sweep note).

**17. Fesl, Turan, Böck, Utschick, arXiv 2309.04014 (venue UNVERIFIED). Status: FULL (text); results FIG.**
- *Problem.* Channel vector (not DOA), N = 64 antennas, P = 1 pilot, B in {1, 2, 3} bits.
- *Idea.* A conditionally Gaussian latent prior (GMM, MFA or VAE) learned from quantised pilots only. Given the latent component, the Bussgang decomposition applies, and a linear MMSE estimator is averaged over components.
- *Result.* FIG only. The text says the proposed estimator beats BLS, Buss-Scov and EM-GM-GAMP over the whole SNR range.
- *Why it matters to us.* A channel-vector baseline. It becomes relevant only if we add a channel experiment. Its learned-prior-from-quantised-data idea is a candidate design for a seed.
- *Quote.* "are outperformed with a considerable performance gap over the whole SNR range" (Sec. VI).

**18. Nguyen, Nguyen, Swindlehurst, FBM-CENet, arXiv 2107.11958 (venue UNVERIFIED). Status: PARTIAL (WebFetch summary, no verbatim quotes).**
- *Problem.* Few-bit massive MIMO channel estimation and data detection, K users, b in {1, 2, 3}, pilot length 5K.
- *Idea.* Unroll gradient ascent on a sigmoid-reformulated ML objective, with per-layer step sizes and a learned pilot (the pilot is the first-layer weight).
- *Result.* Qualitative in the text: slightly beats a one-bit SVM at medium to high SNR at one bit, and beats the others clearly at few bits. No dB values.
- *Why it matters to us.* The closest conceptual cousin of our hybrid: a learned start followed by quantiser-aware refinement. Read the full text before citing any detail.

**19. Doshi and Andrews, arXiv 2211.08635 (journal UNVERIFIED). Status: FULL (text).**
- *Problem.* One-bit mmWave channel estimation from pilots, CDL-A to CDL-E channels.
- *Idea.* A WGAN-GP generator learned from channel data. The channel is estimated by optimising the generator's latent input against one-bit pilot measurements.
- *Result.* The individually trained WGAN-GP beats BG-GAMP by 0.5 dB (CDL-B, C), 1 dB (CDL-A) and 5 dB (CDL-D, E). BG-GAMP's sparsity rate was tuned with genie knowledge.
- *Why it matters to us.* A caution about tuned baselines. Our NOMP and quantiser ML must be tuned under the same rule, on validation seeds only.
- *Quote.* "by a careful tuning of the sparsity rate" (Sec. V-C1, on BG-GAMP).

**20. Park, Kim, Choi, arXiv 2605.08855 (May 2026). Status: ABSTRACT.**
- *Problem.* Beamspace channel denoising for mmWave with low-resolution ADCs.
- *Idea.* A non-learned Bayesian binary hypothesis test under a Bernoulli-complex Gaussian prior, with a closed-form threshold and an FPGA implementation (per abstract).
- *Why it matters to us.* A non-learned beamspace comparator, possibly closer to our setting than the channel papers. Read the full text before deciding whether it is a baseline. No numbers.

**21. Other abstract-only or bibliography-only items. Status: ABSTRACT or BIB-ONLY.**
- *Fesl, Banna, Utschick, arXiv 2405.03542.* A GMM prior picks a mixture component, which feeds a one-bit EM estimator. No numbers read.
- *Sheng et al., Electronics 10(6):738, 2021.* ADCnet plus AtomicNet for DOA with low-bit ADCs. MDPI returned 403, so the body is unread.
- *Zhou et al., arXiv 2408.10501; Karakoca et al., arXiv 2306.08882; He et al., arXiv 2006.16628.* Diffusion-based, cGAN-based and unsupervised beamspace channel estimators with quantised data. Abstract only; latency claims UNVERIFIED.
- *Not found or not read:* Azhdari and Farhang (title not found), Zhan, Xi, Chen (ICICSP 2022, not found), Meng and Zhu generalised SBL for one-bit DOA (ref. 33 of VALSE-EP, not read). Bibliography-only records: Rahman et al., Sun et al., Li and Gao et al., Li et al. (Sensors 2022), Katyal et al., Li et al. (OJCOMS 2021), Xu et al. (TWC 2022).

---

## Part 2. The big picture of low-resolution-ADC estimation (10 bullets)

1. **Peak AGC changes the problem.** At 1 bit only signs survive, so the amplitude scale is lost and decoders are scale-free. At b = 2-3 our peak AGC makes weak paths behave almost like 1-bit (median loss about 2 dB, the pi/2 minimum, at every bit depth).
2. **The exact cell likelihood is prior art.** The probit or interval-censored Gaussian likelihood appears in GAMP-based few-bit estimation (Mo et al. 2018), in GNOMP and in our quantiser ML. Novelty has to be in seeding, speed, robustness or selection, not in the likelihood.
3. **Linearisation fails for sparse beamspace.** Bussgang BLMMSE followed by NOMP is worse than raw NOMP in every cell we ran. The Gaussian assumption behind the arcsine law does not hold for our beams.
4. **Quantisation-aware refinement is the main classical gain.** NOMP (Gaussian) at 1-bit, 15 dB: Pd 0.191. Quantiser ML (13 starts + EM): 0.540. NOMP on ideal hardware: 0.758.
5. **At 15 dB detection is not the bottleneck.** The oracle bound says all three paths are detectable in about 92% of scenes. Yet ML started from the true angles reaches only 0.626, so the headroom is in estimation within 1 degree and in selection.
6. **At 0 dB the third path is information-limited.** Its effective SNR is below the rough 12 dB detectability level in 58-62% of scenes. Its oracle detection probability is 0.39-0.42, so the low-SNR ceilings (0.439 for ML from true angles at 1 bit) are expected.
7. **The second bit helps in the estimation regime.** Multi-start ML improves 0.540 to 0.682 at 15 dB (1 to 2 bits), while the detection theory predicts almost no gain. The theory does not cover strong-signal estimation.
8. **SNR mismatch matters, and at 1 bit the noise level is not identifiable.** ML loses 0.04-0.07 Pd when its SNR is 5 dB off. GNOMP, NOMP-CFAR and VALSE-EP each learn or estimate a noise level in their own way, and each reports sensitivity or a 1-bit caveat.
9. **Learned parts gain where classical methods are weak, not in refinement.** Our CNN seeds help only at 1 bit, 15 dB (+0.032, CI excludes 0). Our unfolded refinement did not beat its initialisation on validation. LoRD-Net's gap to nML is largely a baseline effect. Unrolling mostly buys speed (Monga review).
10. **Most learned work is 1-D, one-bit and under-compared.** The learned DOA papers (SBRI-Net, TransMUSIC, Hu 2024, Yeganegi) are 1-D. Their comparators are MUSIC on unquantised data, OGIR, CNN-DNN, or unquantised MUSIC. Few results are tables; most are figure readings. Only the Hu 2025 SBRI-X line is a quantisation-aware, one-bit single-snapshot comparator.

---

## Part 3. Glossary (plain English)

- **AGC (automatic gain control).** Scales the signal before quantising. Ours is per scene, from the peak of max(|Re|, |Im|) over the 256 beam samples.
- **AQNM.** Additive quantisation noise model: treats the quantiser error as independent Gaussian noise. Used by VALSE-EP only for initialisation and as a baseline input.
- **Bussgang decomposition.** A nonlinear quantiser equals a linear gain plus a distortion that is uncorrelated with the input (but not independent of it).
- **BLMMSE.** LMMSE applied to the Bussgang-linearised output (Li et al. 2017).
- **CFAR (constant false-alarm rate).** A threshold that keeps the false-alarm rate fixed whatever the noise level. NOMP-CFAR uses cell averaging; GNOMP uses a Rao-test threshold.
- **Cyclic refinement.** Re-polishing every earlier tone against the data minus all the other tones. NOMP's feedback step.
- **Cell (quantiser).** The interval of unquantised values that map to one output level. The likelihood is the probability that the noisy value lies in the observed cell.
- **Consistent NOMP.** Our clip-and-rerun loop (projection of the model into the known cells, then NOMP). It is not GNOMP.
- **EM-VAMP / EM-GM-GAMP.** Iterative Bayesian estimators whose sparse prior is learned by EM. Mo et al. 2018.
- **Hungarian matching.** Pairs estimated angles with true angles to minimise total error before scoring.
- **Integrated SNR.** Total path energy over noise, with N samples integrated: about 19.3 dB above our per-sample SNR for an average path, about 13 dB for the weakest of three (median).
- **Learning threshold (SignalNet).** The error of the best constant predictor. A learned estimator should beat it if it used the input.
- **LISTA.** Learned iterative shrinkage-thresholding; ISTA with learned matrices and thresholds.
- **nML.** Near-maximum-likelihood one-bit detector of Choi, Mo, Heath (2016): projected gradient on the relaxed likelihood.
- **NOMP.** Newtonized orthogonal matching pursuit: greedy FFT detection plus Newton refinement (Mamandipoor et al. 2016).
- **Pd (paper-style).** Fraction of scenes where all angle components are within 1 degree after Hungarian matching. Strict Pd counts missed paths as failures.
- **Probit / logistic likelihood.** Probability of a one-bit output as a Gaussian CDF (probit) or a sigmoid (logistic).
- **Rao (score) test.** Tests whether one more sinusoid is present using only the slope of the likelihood at "no sinusoid", so the new amplitude never has to be fitted.
- **SBRI / SBRI-X.** Sparse-Bayes one-bit DOA loops (probit; logistic with shape a, b). SBRI-Net and SBRI-X-Net are the unrolled versions.
- **SNR loss (GNOMP).** How many dB more SNR a B-bit receiver needs to match an ideal one at the same Pd and false-alarm rate.
- **Snapshot.** One time sample of the received vector. Single-snapshot means one per problem.
- **State evolution.** A scalar recursion that predicts the per-iteration error of an AMP-type algorithm, exact only for large i.i.d. Gaussian matrices.
- **Unfolding / unrolling.** Turning T iterations of an algorithm into T network layers with some parameters learned.
- **VALSE-EP.** Gridless variational Bayes with expectation propagation for quantised line spectra (Zhu et al. 2021).


---

## SOURCE FILE: POSITIONING.md
(original path: paper/evidence/adc_program/synthesis/POSITIONING.md)

# Positioning: where our low-resolution-ADC angle estimator stands

Prepared 2026-10-16. Sources: the nine study notes in `D:/ai_ml_project/paper/evidence/adc_program/papers/` and the companion `TAKEAWAYS.md` in this folder. Numbers are as recorded in those notes (our numbers from `RESULTS_SUMMARY.md` via the notes). Nothing was run for this document. Status tags follow `TAKEAWAYS.md`: FULL, PARTIAL, ABSTRACT, FIG (plot only), BIB-ONLY.

Problem being positioned: joint AoA/AoD estimation for an analog mmWave MIMO with 16 x 16 ULAs and 16 x 16 DFT codebooks. Beam-domain measurement Y = W^H H F + Z (16 x 16 complex, one snapshot), L = 3 paths, b-bit mid-rise ADC on Re and Im, per-scene peak AGC, SNR -10 to 25 dB. Metric: paper-style Pd (1 degree per angle after Hungarian matching; mean over SNR groups), strict Pd, RMSE.

---

## 1. Comparison matrix

Columns: Work | Task | Data model | Bits | Snapshots | Known noise / L | Method family | Learned? | Reported accuracy (status) | Cost (as reported) | Code.

| Work | Task | Data model | Bits | Snapshots | Known noise / L | Method family | Learned? | Reported accuracy (status) | Cost (as reported) | Code |
|---|---|---|---|---|---|---|---|---|---|---|
| NOMP, Mamandipoor 2016 (FULL) | 1-D line spectrum | unquantised y = sum g x(w) + z | ideal | 1 | sigma for CFAR; L via CFAR/BIC | greedy FFT + Newton + cyclic refinement | no | ours, 2-D: Pd 0.7581 ideal bank; paper: figures only | ours 5.8 ms/scene (1 thread); paper 6.92 s / 300 runs (N=256) | none; ours is an independent copy |
| NOMP-CFAR, Xu 2023 (FULL) | 1-D, unknown K and sigma | unquantised | ideal | 1 (MMV extension) | sigma unknown; K_max = 2K | NOMP + cell-averaging CFAR, prune/add | no | P_D 0.75 at 14 dB (NOMP) vs 15 dB (NOMP-CFAR): about 1 dB cost (paper) | not stated in note | not stated |
| GNOMP, Zhu 2026 (FULL, published) | 1-D few-bit line spectrum | Q_C(sum a x + eps), uniform, open outer cells | 1, 2, 3, inf (sim) | 1 | sigma known (unknown variant not specified); K via Rao + CFAR | exact cell likelihood, Rao test, Newton, cyclic | no | 1-bit scenario loss 4.8/2.3/0.9 dB (one scenario; theory 4.8/2.3/1); ANM better below 17 dB at 1 bit (paper Fig. 14) | 0.11-0.15 s/scene real data (N=256, range only); 0.056 s vs ANM 13.78 s (N=128 sim) | none found (absence UNVERIFIED) |
| GAMP, Rangan 2011/2012 (FULL arXiv v2) | generic sparse estimation | y = Q(A x + w), separable output | any | 1 | prior and output channel known | AMP with scalar denoisers + Onsager term | no | sim: nonlinear model gains >11 dB over linearised | 10-20 iterations; O(mn) per iteration | none (generic) |
| EM-GM-GAMP / EM-VAMP, Mo, Schniter, Heath 2018 (FULL arXiv v4) | broadband mmWave channel (64x64, 16 delay taps) | quantised CS, Zadoff-Chu pilot (FFT operators) | 1-4 (+ inf) | Np = 1024-5120 training symbols | sigma known; L not needed | EM + GAMP/VAMP | EM learns prior only | NMSE only: 1-bit penalty about 2.5 dB at 0 dB and about 10 dB at 15 dB (plot readings) | MATLAB; VAMP about 3 iterations, GAMP about 8, QIHT about 35 | not stated in note (gampmatlab not inspected) |
| BLMMSE, Li et al. 2017 (FULL arXiv v3) | massive MIMO channel (Rayleigh) | y = Q(Phi h + n) | 1 | tau pilots | SNR known; K known | Bussgang gain + LMMSE | no | error floor -4.40 dB (eq. 18); Fig. 2 about -7.1 dB (plot); ours: BLMMSE+NOMP worse than NOMP in all 4 cells | not stated | none |
| Capacity, Mo and Heath 2015 (FULL) | capacity, not estimation | r = sgn(Hx + n), perfect CSI | 1 | n/a | perfect CSI | capacity bounds | no | 1.96 dB low-SNR loss (eq. 10) | n/a | none |
| VALSE-EP, Zhu, Zhang, Meng 2021 (FULL arXiv draft) | 1-D line spectrum | Q on Re/Im; EP pseudo-measurements | 1-3 | 1 | noise learned by EM; K learned by greedy evidence | variational Bayes + EP | learned hyperparameters only | plots only; "near CRB" claimed; no NOMP/ML comparison | O(N K^3) claimed; no timing | MATLAB repo (not read) |
| SBRI-Net / SBRI-X-Net, Hu, Sun, Zhang 2025 (FULL) | 1-D DOA, sparse arrays (18/10 el.), 2-3 sources | csgn (sign of Re, Im), zero threshold | 1 only | 1 | noise unknown (amplitudes in noise units); K <= 3 | MM/IRLS sparse Bayes, unrolled CNN + FC | yes (CNN for inverse; FC for gaps; slope b) | hit rate on-grid 0 dB: 0.70 vs SBRI-X 0.71 (figure); 3 targets, 0 dB, 10 el.: 0.56 vs 0.245 (figure) | FLOP formulas only; no timing | none |
| SBRI-Net precursor, Hu, Sun, Zhang 2024 (FULL text) | 1-D off-grid DOA | sign of Re, Im | 1 | 1 | not stated | unrolled sparse Bayes, 2 blocks | yes | FIG only; baselines OGIR, CNN-DNN | not stated | none |
| TransMUSIC, Ji, Mao, Xi, Chen (FULL text; ICASSP record UNVERIFIED) | 1-D DOA, ULA M = 8 | 1-bit complex sign / sqrt(2) | 1 | L = 200 | source count learned | Transformer + MUSIC + learned peak finder | yes | FIG only; claims beating unquantised MUSIC | not measured | github Transformer_Music (linked) |
| Yeganegi et al. 2024 (FULL text, partly garbled) | 1-D DOA | one-bit, uniform dither | 1 + dither | several (count UNVERIFIED) | dither | LISTA on dithered covariance | yes | FIG only; baseline MUSIC | not stated | github (linked) |
| Fesl, Turan, Bock, Utschick 2023 (FULL text) | channel vector, N = 64 | Q_B on Re/Im, P = 1 pilot | 1-3 | 1 | SNR known | conditional Bussgang LMMSE with latent GMM/MFA/VAE | yes (prior) | FIG only; text: beats BLS, Buss-Scov, EM-GM-GAMP | not measured | not stated |
| Fesl, Banna, Utschick 2024 (ABSTRACT) | channel | one-bit EM | 1 | ? | ? | GMM prior picks component, then one-bit EM | yes | no numbers read | ? | ? |
| FBM-CENet, Nguyen, Nguyen, Swindlehurst 2021 (PARTIAL) | channel and detection, K users | b-bit Re/Im, N0 known | 1-3 | pilot 5K | N0 known | unrolled gradient ascent on sigmoid-ML, learned pilot | yes | qualitative only | not stated | not stated |
| Doshi and Andrews 2022 (FULL text) | one-bit mmWave channel, CDL-A..E | one-bit pilots, phase-shift quantisation | 1 | one pilot block | genie scale for NMSE | WGAN-GP latent optimisation (QGCE) | yes | WGAN-GP beats BG-GAMP by 0.5-5 dB (text); BG-GAMP sparsity genie-tuned | not stated | not stated |
| Park, Kim, Choi 2026 (ABSTRACT) | beamspace denoiser, low-res ADC | composite noise model | low-res | ? | ? | Bayesian binary test, closed-form threshold (non-learned) | no | abstract only | FPGA (abstract) | none stated |
| SignalNet, Dreifuerst and Heath 2022 (FULL arXiv v2) | 1-D sinusoid decomposition, N = 64 | Q_b on Re/Im, unit-norm AGC | 1, 3 | 1 | SNR not defined; m learned | CNN detector + successive CNN estimator | yes | digitised: 3-bit Chamfer worse than classical at -20/-15 dB; frequency threshold (Eq. 45) appears wrong | <1 ms on GPU (claimed, not measured) | none for SignalNet |
| LoRD-Net, Khobahi et al. 2021 (FULL arXiv v1) | BPSK detection, 128 x 16, channel unknown | sign of y - b, real-valued | 1 only | 1 vector per detection; B pilots | C = I known; channel learned from pilots | unfolded relaxed one-bit ML + PSD preconditioners, surrogate H | yes | digitised: nML 1.04e-2 vs LoRD-Net 6.07e-4 at 8 dB (paper); our faithful nML 7.48e-4 | 30 layers vs 700 nML iterations; no timing | none usable (README only) |
| Algorithm unrolling review, Monga et al. 2021 (FULL review) | none (review) | n/a | n/a | n/a | n/a | unrolling recipe | n/a | second-hand numbers only | n/a | n/a |
| Abstract-only group: Sheng 2021; Zhou 2024; Karakoca 2023; He 2020 (ABSTRACT) | DOA / channel | low-bit or one-bit | 1 or low | ? | ? | ADCnet+AtomicNet; diffusion; cGAN; LDGEC | yes | no numbers read | "10x latency" claim UNVERIFIED | none stated |
| **Our previous hybrid (CNN seeds + quantiser ML), project** | 2-D AoA/AoD, 16 x 16 beamspace, L = 3 | Y = W^H H F + Z, b-bit mid-rise, peak AGC | 1, 2 | 1 | sigma known for ML; L = 3 given to all | learned heat-map seeds, then exact cell likelihood with LM and EM | yes (seeds only) | 1-bit 15 dB: 0.572 vs ML 0.540 (+0.032, CI excludes 0; replicated +0.028, +0.036); 2-bit 15 dB: 0.687 vs 0.682 (tie); 0 dB: tie (1-bit 0.274 vs 0.275; 2-bit 0.471 vs 0.476) | ML 1 start 93.8 ms; ML all starts 482.4 ms; CNN 6.2 ms (1 thread). Hybrid latency row not in the notes | ours (adc_program/finetune) |
| **Our CNN read-out alone, project** | same | same | 1, 2 | 1 | sigma-free | CNN, one pass | yes | 1-bit 15 dB 0.419; 2-bit 15 dB 0.593; 1-bit 0 dB 0.239; 2-bit 0 dB 0.438. 78-92% of ML Pd | 6.2 ms (1 thread) | ours |
| **Our unfolded-v2 decoder (previous attempt), project** | same | same | 1, 2 | 1 | known sigma | unfolded NOMP / quantiser LM with learned step, hypernet, fusion, selector, stop head | yes | validation null: front end 0.6827 to 0.6854; S2B 0.6864 to 0.6788; S2A best 0.6851 < 0.6864. S3 and test never run | 98-101 ms vs NOMP 4.8-6.9 ms | ours (not published) |
| **Our planned network (not built)** | same | same | 1, 2 | 1 | known sigma at first; sigma-mismatch arm | LoRD-Net-style ablation: classical LM with learned surrogate sigma_eff and selection score, PSD preconditioners, staged training from classical init | yes (few scalars) | none yet | target not yet set; latency must be measured on 1 thread | ours (to build) |

Reading the matrix. Three facts stand out. (1) Every learned few-bit method above is 1-D, or channel-vector, or NMSE-only, except our own work. (2) Only the Hu 2025 one-bit line and our hybrid compare against a sparse, quantisation-aware baseline on a sparse problem. Hu 2025 compares with its own probit parent (SBRI) and with one-bit sparse methods (SLIM, LIKES, SPICE, OGIR, CNN-DNN), but not with NOMP or with multi-start exact-cell ML. (3) Almost every literature accuracy number is a plot reading; the only text-quoted numbers are the Doshi and Andrews dB gains, the GNOMP loss scenario, the Mo et al. NMSE trends, and the Hu et al. hit-rate readings.

---

## 2. The gap our work can fill (stated cautiously)

**What the surveyed literature does not contain (verified in the notes; the survey covers 9 full notes plus the 12-work sweep).**
- No surveyed work estimates a joint (AoA, AoD) pair from a single 16 x 16 low-resolution beam sweep with peak AGC, L known, at 1 or 2 bits.
- No learned few-bit estimator in the set is compared against NOMP or against exact-likelihood quantiser ML on a sparse problem. The sweep note's conclusion says the same; it checked full texts for most entries and abstracts for the rest.
- The few-bit line-spectrum papers (GNOMP, VALSE-EP, SignalNet) are 1-D. GNOMP compares against ANM and Bayesian methods in 1-D; VALSE-EP compares only against VALSE; SignalNet has no ML or NOMP baseline and states no other quantisation-aware sinusoid estimator exists in its comparisons.
- The few-bit mmWave estimators (Mo et al. 2018, Fesl 2023, Nguyen 2021, Doshi and Andrews 2022) measure NMSE or rate, not angle accuracy, and use fully digital or channel-vector settings.

**Gap statement (what we can defensibly claim to fill).**
A matched-information, same-metric comparison in the 2-D beam domain at 1 and 2 bits, in which the strongest quantisation-aware classical methods are run on the same test banks, and in which a learned component is tested against a training-free seed. Specifically:
1. The quantiser-ML baseline with multi-start LM and EM, the GNOMP-2D extension (CFAR and known-L modes), the EM-VAMP-seeded ML (Mo et al. adapted), and the SBRI-X loop on our 2-D dictionary (1-bit only) are all run under the same cells, metrics and knowledge.
2. Learned seeds (our CNN) are compared with training-free seeds (EM-VAMP) on the same banks. This is the decisive control. Without it, the learned part is not shown to be needed.

**What our verified evidence already supports (narrow).**
- Network seeds followed by an unchanged exact-cell refinement beat multi-start quantiser ML only at 1 bit, 15 dB: 0.572 vs 0.540 (+0.032, CI excludes 0, replicated +0.028 and +0.036). They tie at 1-bit 0 dB, and at 2 bits at both SNRs.
- A sigma-free CNN read-out reaches 78-92% of multi-start ML Pd at about 1/80 of its latency (6.2 ms vs 482.4 ms, 1 thread).
- The learned refinement components did not improve validation over their classical initialisation (unfolded-v2). This is a negative result and must be reported as one.
- The exact cell likelihood is prior art (GAMP framework, Mo et al. 2018, GNOMP). Our novelty can only be the seeding, the cost trade-off and the sigma-free read-out, not the likelihood.

**What we must not claim until the runs exist.**
- That we beat GNOMP (2-D or 1-D), EM-VAMP, SBRI-X, NOMP-CFAR or VALSE-EP.
- That a network is needed for seeding (until EM-VAMP-seeded ML is compared on the same banks).
- Any unknown-L result under quantisation (no such result exists; only unquantised M7 results do).
- Any result at 3-4 bits, any out-of-range SNR result below -10 dB or above 25 dB, or anything about hardware.
- That the hybrid is cheaper than multi-start ML by a stated factor: the notes give "about 1/5" in two places, but the latency table has no hybrid row. Check RESULTS_SUMMARY before quoting.

---

## 3. Mandatory baselines (priority, status, feasibility on 8 logical CPUs and about 0.8 GB free RAM)

Priority definitions. P1: needed before any claim of beating the state of the art. P2: needed if we cite the work as the closest comparator. P3: cite, or report as an ablation only.

| # | Baseline | Priority | Status | Feasibility on our CPU | Note |
|---|---|---|---|---|---|
| 1 | Quantiser ML, multi-start (13 starts + EM), known sigma and L; plus a +-5 dB sigma-mismatch arm | P1 | Run (fresh seeds, 1 bit and 2 bit at 0 and 15 dB) | Have it: 93.8 ms (1 start), 482.4 ms (all starts) per scene, 1 thread | The strongest classical reference; the mismatch arm is needed because ML loses 0.04-0.07 Pd at 5 dB off. |
| 2 | NOMP, 2-D, gamma = 4, R_c = 3 (ideal and quantised input) | P1 | Run (ideal Pd 0.7581; 1-bit 15 dB 0.191) | Have it: 5.8 ms per scene | Report the deviations (no RAC, clipped steps, 4 seed steps). |
| 3 | Consistent NOMP (clip-and-rerun) | P1 | Run (1-bit 15 dB 0.237) | Have it: 76.9 ms per scene | Not GNOMP. Do not label it so. |
| 4 | GNOMP extended to 2-D (CFAR mode P_FA = 0.01, N = 256; and known-L mode, L = 3, reported with strict Pd) | P1 | NOT RUN | High: one greedy pass, FFT Rao test, 2x2 Newton | Unit-test first in 1-D against the paper: theory losses 4.8/2.3/1 dB (Sec. V-B) and the Sec. V-C example, which should stop after two detections near 2.198 and 2.401. Credit as "GNOMP (Zhu et al. 2026) extended by us to 2-D". |
| 5 | EM-VAMP-seeded quantiser ML, Mo et al. 2018 adapted to 16 x 16: V0 (G = 1), V1 (G = 4, 8, damped), V2 (V1 + one quantiser-ML refinement) | P1 | NOT RUN (no EM-VAMP result exists in any note) | Medium-high: a few 16 x 16G matrix products per iteration; damping needed; report divergence counts | Decisive control: EM-VAMP-seeded ML vs CNN-seeded ML on banks 12000-12999 with paired bootstrap. The on-grid V0 ceiling is 17.8% within 1 degree, so report it as faithfulness only. |
| 6 | Learned-method controls: blind floor; size-matched MLP and CNN; label-shuffled network; noise-input network | P1 | Blind floor measured on the SignalNet-style geometry (Pd 0.012-0.021); other three NOT RUN | High for the blind floor (done) and for the small networks; check training memory under about 0.8 GB free RAM | SignalNet argues that a threshold test alone is weak; label-shuffle and noise-input are the proposed stronger tests. |
| 7 | SBRI-X iterative loop (Hu 2025, Algorithms 3-4) on the 2-D (u, v) dictionary, 1 bit only | P2 | NOT RUN | Medium: matrix-free CG with FFT operators; MM bound valid only for a = 1 | Report 2-bit as "not designed for b > 1" rather than as a fair 2-bit baseline. |
| 8 | SignalNet-style successive estimator adapted to 2-D beamspace (our adaptation; no code) | P2 | NOT RUN | Medium: paper budget is 100,000 samples; reduce and chunk to fit RAM | Label as "SignalNet-style (our adaptation)". Threshold-normalised loss needs our prior variance. |
| 9 | Li et al. BLMMSE + NOMP | P2 | Run (negative: below raw NOMP in all 4 cells) | Have it | Report as a negative result; not the strongest linear baseline. |
| 10 | SBRI-X-Net (learned, Hu 2025) | P2 optional | NOT RUN | Low-medium: paper trains 1e6 scenes on GPUs | Only if time allows and only at a reduced budget. |
| 11 | LoRD-Net-style ablation inside our framework: learned surrogate sigma_eff and selection score, PSD preconditioners, staged training, same 13-start search | P3 (ablation, not a baseline) | NOT RUN | High (cheap) | Must include the non-learned "same search, true model" control, since LoRD-Net's own gap to nML is largely a baseline effect. |
| 12 | Park et al. 2026 non-learned beamspace denoiser | P3 | Not read (abstract only) | Unknown until full text is read | Decide after reading the full text. |
| 13 | Atomic-norm (ANM) for 2-D | P3 | NOT RUN | Low: GNOMP reports 13.78 s per scene for ANM at N = 128 (1-D); a 2-D SDP on 16 x 16 would be heavier (our inference, UNVERIFIED) | Cite; run only if time allows. |
| 14 | TransMUSIC | P3 | NOT RUN | Low: needs L = 200 snapshots and unquantised comparators; we have one snapshot | Cite only. |
| 15 | Fesl 2023 (EM-GM-GAMP, BLS) | P3 | NOT RUN | Medium; channel-vector only | Only if we add a channel experiment. |
| 16 | VALSE-EP | P3 | NOT RUN | Low: 1-D method; a 2-D version would be our own derivation | Cite. Do not call our extension "VALSE-EP". |
| 17 | OGIR (Hu 2024's baseline) | P3 | NOT RUN | Not checked | Cite. |

The minimum set needed to claim anything about the state of the art is rows 1-6. Rows 1-3 and 9 already exist. Rows 4-6 are the gap.

---

## 4. Fair-comparison rules

1. **Same data.** Test banks 12000-12999 (1000 scenes per cell), fresh adversarial banks 13000-13999. Training seeds 80,000,000 and up; validation 81,000,000 and up. Tune only on validation seeds.
2. **Same quantiser.** Our per-scene peak AGC and step 2A/2^b (stress_sim.adc). Note that acommon.adc_cells closes the outer cells at +-A, whereas GNOMP and Li keep them open. State which convention each run uses, and run the other if the difference matters.
3. **Same measurement operator.** W and F are the same 16-point DFT codebooks for every method, including the learned ones.
4. **Same knowledge, stated per method.** L = 3 given to every method (state that Mo et al. and GAMP do not need L, and that GNOMP-CFAR estimates it). Noise known to ML and EM-VAMP; report the +-5 dB mismatch arm for each. SBRI-X uses no sigma but has a hand-set (a, b). Report what each method was told.
5. **Same metrics.** Paper-style Pd and strict Pd (missed paths count as failures; needed for any CFAR method that stops early), RMSE in degrees after Hungarian matching. Do not compare our Pd with the papers' MSE, NMSE, Chamfer or hit-rate numbers; their definitions differ.
6. **Same statistics.** Paired bootstrap, 2000 resamples within SNR groups, seed 0. Claim a difference only when the 95% CI excludes zero. Report the replicate seed as well.
7. **Same cost measurement.** Latency on one thread, per scene, on the same CPU (s6_latency.json protocol). Report memory and any divergence counts.
8. **Same tuning budget.** Damping, grid oversampling G, iteration counts, step and kappa are tuned on validation seeds only, under one rule for all methods. Do not tune a baseline less than the proposed method (LoRD-Net's own nML baseline is the warning case).
9. **Include the strongest non-learned method with the same search.** Compare the network against quantiser ML with the same starts and candidates, not only against NOMP.
10. **Report negative results.** The unfolded-v2 null result, the BLMMSE result and the LoRD-Net nML gap all go in the report.
11. **Do not transfer published numbers.** Figure readings from the literature are context only. Our baselines are re-run on our banks.

---

## 5. Conflicts and corrections found while synthesising (must be fixed before reuse)

1. **VALSE-EP DOI.** The sweep note gives 10.23919/JCC.2021.10.005 as if verified. The valse_ep note says the DOI was not seen in any source it opened and is UNVERIFIED. Do not cite that DOI.
2. **VALSE-EP pages 77-95.** From a search snippet only (UNVERIFIED in the valse_ep note).
3. **Consistent NOMP vs GNOMP.** The unfolding survey (row [33]) calls consistent NOMP the GNOMP-like baseline; the gnomp note says that is wrong. Consistent NOMP is a clip-and-rerun loop; GNOMP has never been run here.
4. **Unfolded-v2 files.** bcommon.py, ucore.py, DESIGN.md and criteria.json say "GNOMP-style" or "unfolded from GNOMP". The decoder is unfolded from NOMP and shares only GNOMP's likelihood. The files are outside the notes' folder and were not edited.
5. **GNOMP unknown-noise runtime.** The survey says 3.5-4x. The gnomp note gives 3.55-3.60x in simulation and 5.7-7.5x on real data. Use the note's numbers.
6. **GNOMP source status.** The foundations note could not open the IEEE Xplore page and marks Xplore fields UNVERIFIED. The gnomp note read the published IEEE HTML on 2026-10-16. For GNOMP, the gnomp note supersedes the foundations note.
7. **NOMP-CFAR Xplore fields.** Volume, issue and pages are UNVERIFIED at Xplore; they match only the GNOMP bibliography and the Crossref early-access record.
8. **Two different "Mo" papers.** Mo and Heath 2015 (one-bit capacity, bussgang note) and Mo, Schniter, Heath 2018 (few-bit channel estimation, mo2018 note). Always cite the year and author list in full.
9. **Hybrid latency.** Two notes say the hybrid costs "about 1/5" of multi-start ML. The latency table in the notes has no hybrid row. Verify in RESULTS_SUMMARY before quoting.
10. **SignalNet thresholds.** The paper's frequency thresholds (Eq. 45) appear wrong by a mean-versus-variance mix-up (our Monte Carlo). Do not use the paper's thresholds for any comparison.
11. **Hu 2025 RMSE units.** The text's 2-degree definition conflicts with the plotted RMSE axes. Use only the ordering of RMSE curves. Fig. 6(d) and 6(f) disagree at (a, b) = (1, 1).
12. **LoRD-Net nML.** The paper's nML is about 5x (4 dB) and 14x (8 dB) worse than our faithful nML. The cause is UNVERIFIED. The LoRD-Net "win over nML" should not be cited as evidence that learned surrogates beat their own parent.
13. **TransMUSIC venue.** ICASSP 2024 comes from an index record and is UNVERIFIED on IEEE.

---

## 6. Source files

- Study notes: `D:/ai_ml_project/paper/evidence/adc_program/papers/{foundations,gnomp,mo2018,lordnet,signalnet,onebit_unrolled,valse_ep,bussgang_power,sweep}.md`.
- Our logs cited above: `papers/bussgang_power_check.log`, `papers/gnomp_oracle_pd_our_cells.log`, `papers/snrloss_our_cells.log`, `papers/signalnet_blind_ours.log`, `papers/mo2018_grid_error.log`, `papers/check_hu2025_math.log`.
- Companion document: `D:/ai_ml_project/paper/evidence/adc_program/synthesis/TAKEAWAYS.md`.
