# Literature surveys: baselines in DL AoA/AoD papers, when deep learning helps, unfolding

Verified surveys (about 100 references): why DL papers omit NOMP, when learned estimators beat model-based ones, how unfolded decoders can beat ML-type estimators.


---

## SOURCE FILE: lit/baselines_survey.md
(original path: paper/evidence/deep_research/lit/baselines_survey.md)

# Why DL AoA/AoD papers skip NOMP / gridless super-resolution: verified baseline survey (2026-10-15)
Method: each source was opened online (arXiv/ar5iv full text, Crossref/OpenAlex records, repository pages) or read as a local full-text PDF (D:/ai_ml_project/papers). Keyword counts (NOMP/OMP/MUSIC/ANM/ML/CRB) for 29 extracted texts: `keyword_scan.py` -> `keyword_scan.log`. The full texts stay in the session scratchpad and are not copied here. Every number below is quoted from the cited source; none is computed here. Rk = reference list (Section 5).

## 1. Benchmark papers used by this project (both match paper/latex/references.bib)
- R1 Lloria, Roger, Botella-Mascarell, Cobos, IEEE Trans. Veh. Technol. 75(6):10200-10210, Jun 2026, doi:10.1109/TVT.2025.3637908 (bib key `Lloria2026aoa`; this is the paper behind the TVT_Blob_Inference evaluator).
- R2 Meneses-Albalá, Villaescusa, Badía, León, Botella-Mascarell, Roger, J. Supercomputing 82(3), art. 112, Feb 2026, doi:10.1007/s11227-026-08246-6 (`MenesesAlbala2026energy`).

## 2. DL papers (2018-2026): which baselines they actually ran
| # | Paper | Task / DL model | Classical baselines run | Gridless SR baseline? | Side info given to baselines | Claimed gain |
|---|---|---|---|---|---|---|
| 1 | R1 (+R3) | analog-BF joint AoA/AoD; ResNet/U-Net heatmap + blob detection | TSDCE (SIC + 2D-ACF), DFT-CEA (N_DFT=1024), CRLB; LS/OMP left out because "TSDCE outperformed" them | No (0 NOMP/ANM hits) | L given to all methods; same QxP pilots | U-Net Pd above both baselines across the whole SNR range |
| 2 | R2 | same task; U-Net fine-tuned under phase errors, Jetson energy | none (base U-Net vs fine-tuned U-Net) | No | n/a | RMSE 0.28->0.27 at 15 dB (~3.6 %); Pd up by at most 1 pp |
| 3 | R4 | beamspace mmWave CE; LDAMP (unfolded D-AMP + denoising CNN) | AMP, D-AMP, SCAMPI, SD | No | not stated | "significantly outperforms" CS algorithms |
| 4 | R5 | hybrid mmWave CE + precoding; DLCS | OMP, DGMP (on-grid) | No | not stated | lower NMSE, higher SE |
| 5 | R6 | wideband hybrid mmWave CE; DL-CS + grid refinement | SW-OMP (dictionaries 2N..8N), CRLB | No | not stated | CRLB gap 1-1.5 dB vs 4-10 dB for OMP; complexity ~2 orders lower |
| 6 | R7 | DOA; CNN per angular sector (DeepMUSIC) | MUSIC, root-MUSIC, MLP, CRB | No | not stated | more accurate, least computation time |
| 7 | R8 | low-SNR DOA; CNN on sample covariance | MUSIC, R-MUSIC, l2,1-SVD, MLP, CRLB | No | K known in fixed-K tests | best at low SNR, no parameter tuning |
| 8 | R9 | DOA; learned covariance + root-MUSIC/ESPRIT (SubspaceNet) | MUSIC, root-MUSIC, ESPRIT, spatial smoothing, CNN, DA-MUSIC | No | M not assumed known | beats model-based and DL baselines |
| 9 | R10 | DOA with imperfect array; DAE + DNN | MUSIC-like, RBF, DOA-AI | No | source count unknown | lower RMSE (abstract) |
| 10 | R11, R12 | bistatic ISAC joint AoA/AoD; complex NN / MLP | grid-search MLE (G=180), CRB; 2D MUSIC | No | MLE given delays/Doppler | close to CRB at lower cost than MLE |
| 11 | R13 | bistatic ISAC AoA/AoD/ToA; IFFT-C2VNN vs own parametric PARAMING | Bartlett, MUSIC, DML, root-MUSIC, CRB | Own PARAMING only | M=3 by default | DL faster (0.06 s vs 0.26 s), but PARAMING closest to CRB at high SNR; DL "stagnates at very high SNR" |
| 12 | R14 | 1-D line spectra; DeepFreq | periodogram, MUSIC, CBLasso, PSnet; AIC/MDL/SORTE | CBLasso (convex, gridless) | m known in FNR test | best at low-mid SNR; CBLasso equal at high SNR (1.71 s vs 42 ms) |
| 13 | R16 | 1-3 bit quantized sinusoids; SignalNet | periodogram, AIC, MDL, EM-VAMP (on-grid) | No | m known to estimator | beats them in MSE/Chamfer error |
| 14 | R17 | frequency / radar range profiles; complex Swin transformer | periodogram, MUSIC, OMP, cResFreq | No | not stated | better at low SNR, fewer parameters than cResFreq |
| 15 | R18 | multi-tone frequency; SNR-adaptive DL (SAFE) | periodogram, MUSIC, PMCD, SwinFreq, CVSwinFreq | No | K known and unknown (AIC) | NN-RMSE down 56.67 % vs best existing method (-10..0 dB) |
| 16 | R19 | 1-D/2-D LSE; unrolled neural pursuit (NeuPLSE) | OMP, VALSE, Superfast, ANM-Net, ADMM-Net, UNet, CRLB | Yes (VALSE, Superfast), NOMP not cited | RMSE conditioned on correct order | VALSE needs 137x the multiplications; 273.18 vs 5.15 ms (1-D sparse) |
| 17 | R20 | 60 GHz phased-array DOA; MLP (BeamSeek) | correlation (codebook) baseline | No | not stated | up to 8x lower average error |
| 18 | R21 | DOA; CNN regression | MUSIC, beamforming, CRLB | No | not stated | no gain at low SNR with 1 source; largest gains under model mismatch; CNN estimates biased |
| 19 | R22 | delay-Doppler; CNN + optional Gauss-Newton | iterative ML (RIMAX-type, ref. Richter 2005), CRB, EDC | Yes (iterative ML) | not stated | raw CNN saturates above about -20 dB; reaches CRB after 10 Newton steps; 19/60 ms vs 11.9 s |
| 20 | R23 | FDD massive MIMO angle-delay; YOLO + Newton refiner | NOMP, LMMSE, beam tracking, CS-OMP | Yes (NOMP) | L unknown | "nearly the same accuracy" as NOMP; NOMP >5 min vs YOLO <2 s (M=N=128, L=10) |
| 21 | R24 | near-field XL-MIMO; CKNet keypoints + small NOMP refiner | LS, far-field NOMP, P-SIGW, near-field NOMP | Yes (NOMP variants) | CKNet assumes known path count | about 5 dB NMSE better than NNOMP after refinement; complexity only analytic |

## 3. Learned methods compared against NOMP (all found)
- R23 and R24 run NOMP. Both keep Newton/NOMP refinement inside their own pipeline: the network only replaces NOMP's coarse detection. R23 matches NOMP accuracy at much lower run time. R24 beats NNOMP only after its NOMP refiner; the raw CKNet output is worse than NNOMP.
- R25 (abstract only) adds DL to NOMP because "the performance of NOMP deteriorates severely" at low SNR. R22 is the closest pure-CNN case, and its baseline is iterative ML, not NOMP: the CNN alone saturates and reaches the CRB only after Newton refinement.
- No NOMP in DeepFreq (R14), SignalNet (R16), SwinFreq (R17), SAFE (R18) or NeuPLSE (R19); all have 0 NOMP hits, and NeuPLSE omits NOMP even from its references (cResFreq R15 was not read). R26 calls NOMP state of the art but does not run it.
- Searches turned up unfolded OMP/MP networks (e.g., MOMPnet, R32) but no unfolded or "learned NOMP". I found no paper comparing a pure network against NOMP for analog-mmWave joint AoA/AoD.

## 4. Reasons for the omission: what sources state vs my inference
- STATED, baseline lineage: R1 chose TSDCE/DFT-CEA because earlier work showed TSDCE beat LS and OMP, so the chain never includes NOMP or ANM. R4-R6 compare only with on-grid OMP/AMP, and R6 notes that grid dictionaries miss off-grid AoA/AoD.
- STATED, speed concerns: R23 says NOMP's O(LMN log MN) cost leads to "considerably long" processing. R26 says NOMP/RELAX are "time-consuming when the model order is large" and ANM (SDP) is "computationally complicated". R6 says optimization algorithms "demand considerable computational complexity". R14 times CBLasso at 1.71 s. Counter-evidence: R27 reports that NOMP is faster than AST, Lasso and MUSIC in all four of its scenarios.
- STATED, problem framing: covariance/multi-snapshot DOA papers (R7-R9) benchmark against the MUSIC family. R14 says the only count estimators "rely on an eigendecomposition", but NOMP already had a CFAR stopping rule (R27). R16 says no algorithm handled quantized data, but VALSE-EP (R28, gridless, quantized) appeared in 2018. The date conflicts are my reading.
- STATED, DL vs strong parametric methods: where a strong parametric method is included, the network loses or ties at high SNR (R13, R14, R21, R22, R23).
- STATED, general critiques: R29 says a trained network cannot beat a known optimal algorithm; DL helps mainly to cut complexity or to handle nonlinear hardware. R30: neural-IR gains often come from weak or untuned baselines. R31: DL PHY research neglects the accuracy-generalization trade-off. NULL: I found no published critique that names the missing NOMP/ANM baselines in DL AoA/AoD work.
- INFERENCE (mine): NOMP comes from the frequency-estimation/radar literature, while mmWave DL papers inherit OMP/AMP baselines from compressed-sensing channel estimation. Of the 20+ learned-method texts checked, only R23 and R24 run NOMP, and both use Newton refinement in their own pipeline. R26 mentions NOMP; the rest never cite it. Side information is not the reason: L/K is already given to the baselines (R1, R8, R14, R16), so NOMP with known L would be a like-for-like comparison. A weak-baseline publication incentive (R30) would be consistent with this pattern but is not proven.

## 5. References (V = verified: metadata plus the supporting text read; A = abstract/metadata only)
- R1 "Deep-Learning-Based AoA and AoD Estimation in Analog Millimeter Wave MIMO Systems", Lloria et al., IEEE TVT 2026, doi:10.1109/TVT.2025.3637908. V (Crossref, OpenAlex, local PDF). Supports: baselines, the reason for dropping LS/OMP, L given to all methods, U-Net Pd claim.
- R2 "Energy and robustness trade-offs in adaptive neural mmWave channel estimation on edge devices", Meneses-Albalá et al., J. Supercomput. 2026, doi:10.1007/s11227-026-08246-6. V (Crossref, local PDF). Supports: no classical baseline; 3.6 %/1 pp gains.
- R3 "A ResNet Approach for AoA and AoD Estimation in Analog mmWave MIMO Systems", Lloria et al., IEEE PIMRC 2024, doi:10.1109/PIMRC59610.2024.10817260. V (OpenAlex, local PDF). Supports: TSDCE/DFT-CEA/CRLB only; 0 NOMP hits.
- R4 "Deep Learning-Based Channel Estimation for Beamspace mmWave Massive MIMO Systems", He, Wen, Jin, Li, IEEE WCL 7(5):852-855, 2018, doi:10.1109/LWC.2018.2832128 (arXiv:1802.01290). V. Supports: row 3.
- R5 "Sparse Channel Estimation and Hybrid Precoding Using Deep Learning for mmWave Massive MIMO", Ma, Qi, Zhang, Cheng, IEEE TCOM 2020, doi:10.1109/TCOMM.2020.2974457 (arXiv:2002.06380). V (arXiv text; journal metadata via OpenAlex). Supports: OMP/DGMP-only baselines.
- R6 "Deep Learning-Based Frequency-Selective Channel Estimation for Hybrid mmWave MIMO Systems", Abdallah, Celik, Mansour, Eltawil, IEEE TWC 2021, doi:10.1109/TWC.2021.3124202 (arXiv:2102.10847). V. Supports: SW-OMP baseline, complexity motivation, off-grid remark.
- R7 "DeepMUSIC: Multiple Signal Classification via Deep Learning", Elbir, IEEE Sensors Lett. 4(4), 2020, doi:10.1109/LSENS.2020.2980384. V. Supports: row 6.
- R8 "Deep Networks for Direction-of-Arrival Estimation in Low SNR", Papageorgiou, Sellathurai, Eldar, IEEE TSP 69:3714-3729, 2021, doi:10.1109/TSP.2021.3089927. V (ar5iv). Supports: row 7.
- R9 "SubspaceNet: Deep Learning-Aided Subspace Methods for DoA Estimation", Shmuel, Merkofer, Revach, van Sloun, Shlezinger, IEEE TVT 74(3), 2025, doi:10.1109/TVT.2024.3496119. V (local PDF). Supports: row 8.
- R10 "Robust DoA Estimation Using Denoising Autoencoder and Deep Neural Networks", Chen, Shi, Gu, Shim, IEEE Access 10:52551-52564, 2022, doi:10.1109/ACCESS.2022.3164897. V (local PDF). Supports: row 9.
- R11 "Complex Neural Network Based Joint AoA and AoD Estimation for Bistatic ISAC", Naoumi, Bazzi, Bomfin, Chafii, IEEE JSTSP 18(5):842-856, 2024, doi:10.1109/JSTSP.2024.3387299. V (local PDF). Supports: grid MLE + CRB baselines.
- R12 "Deep Learning-Enabled Angle Estimation in Bistatic ISAC Systems", Naoumi et al., IEEE GC Wkshps 2023, pp. 854-859, doi:10.1109/GCWKSHPS58843.2023.10464930. V (local PDF). Supports: 2D MUSIC baseline.
- R13 "High-Resolution Sensing in Communication-Centric ISAC: Deep Learning and Parametric Methods", Naoumi et al., IEEE JSAC 44:2201-2216, 2026, doi:10.1109/JSAC.2025.3639350 (arXiv:2509.02137). V (arXiv HTML). Supports: parametric beats DL at high SNR; timing.
- R14 "Data-driven Estimation of Sinusoid Frequencies", Izacard, Mohan, Fernandez-Granda, NeurIPS 2019, arXiv:1906.00823. V (full text). Supports: baselines, m known, CBLasso parity and timing, "eigendecomposition-only" claim.
- R15 "Complex-Valued Frequency Estimation Network and Its Applications to Superresolution of Radar Range Profiles" (cResFreq), Pan, Zhang, Deng, Wu, IEEE TGRS 60, 2022, doi:10.1109/TGRS.2021.3117298. A (Crossref/OpenAlex only; content not read).
- R16 "SignalNet: A Low Resolution Sinusoid Decomposition and Estimation Network", Dreifuerst, Heath, IEEE TSP 70:4454-4467, 2022, doi:10.1109/TSP.2022.3201336. V (arXiv text). Supports: baselines; "no other algorithms" for quantized data.
- R17 "Frequency Estimation Using Complex-Valued Shifted Window Transformer", Smith, Torlak, arXiv:2309.09352, 2023. V. Supports: row 14.
- R18 "Frequency Estimation Based on SNR-adaptive Frequency Estimator Under Wide SNR Range", Jung, Paek, Jung, Kong, arXiv:2609.07034, 2026. V. Supports: row 15.
- R19 "Low-Complexity Neural Pursuit for Line Spectral Estimation", Liu, Jiang, Yuan, IEEE TSP 74:3317-3332, 2026, doi:10.1109/TSP.2026.3715966 (arXiv:2609.22731). V (arXiv HTML). Supports: row 16; NOMP absent from its references. Note: OpenAlex lists 2 more authors (Xu, Hua).
- R20 "BeamSeek: Deep Learning-based DOA Estimation for Low-Complexity mmWave Phased Arrays", Sharma et al., arXiv:2508.13075, 2025. V (local PDF; arXiv listing). Supports: row 17.
- R21 "Convolutional Neural Networks for Direction of Arrival Estimation Compared to Classical Estimators and Bounds", Bell, Adhikari, Brown, IEEE Access 13:25533-25545, 2025, doi:10.1109/ACCESS.2025.3538997. A (abstract via URI repository). Supports: row 18.
- R22 "Wireless propagation parameter estimation with convolutional neural networks", Schieler, Semper, Thomä, Int. J. Microw. Wirel. Technol. 17(5):892-899, 2025, doi:10.1017/S1759078725000431 (arXiv:2506.23621). V. Supports: CNN saturation, Newton refinement reaching the CRB, timings.
- R23 "Deep Learning-Based FDD Non-Stationary Massive MIMO Downlink Channel Reconstruction", Han, Li, Jin, Wen, Ma, IEEE JSAC 38(9):1980-1993, 2020, doi:10.1109/JSAC.2020.3000836 (arXiv:2002.09858). V. Supports: DL vs NOMP accuracy/time; NOMP complexity statement.
- R24 "Keypoint Detection Empowered Near-Field User Localization and Channel Reconstruction", Li, Han, Lu, Jin, Zhu, Wen, IEEE TWC 24(7):5664-5677, 2025, doi:10.1109/TWC.2025.3548626 (arXiv:2501.11844). V (arXiv HTML). Supports: about 5 dB over NNOMP after its NOMP refiner.
- R25 "DL-Aided NOMP: a Deep Learning-Based Vital Sign Estimating Scheme Using FMCW Radar", Chang, Lin, Lin, Chung, Lee, IEEE VTC2020-Spring, doi:10.1109/VTC2020-Spring48590.2020.9128552. A (OpenAlex abstract). Supports: NOMP degrades at low SNR; DL used to aid NOMP.
- R26 "Model-Based Neural Network and Its Application to Line Spectral Estimation", Jiang, Zhang, Zhang, arXiv:2202.06485, 2022. V (full text). Supports: NOMP named state of the art but not run; "time-consuming" and SDP-cost claims.
- R27 "Newtonized Orthogonal Matching Pursuit: Frequency Estimation Over the Continuum", Mamandipoor, Ramasamy, Madhow, IEEE TSP 64(19):5066-5081, 2016, doi:10.1109/TSP.2016.2580523 (arXiv:1509.01942). V. Supports: near-CRB accuracy, faster than AST/Lasso/MUSIC, CFAR stopping rule.
- R28 "Grid-less Variational Bayesian Inference of Line Spectral Estimation from Quantized Samples", Zhu, Zhang, Meng, arXiv:1811.05680, 2018. A. Supports: a gridless quantized LSE method existed before SignalNet.
- R29 "Two Applications of Deep Learning in the Physical Layer of Communication Systems", Björnson, Giselsson, IEEE SPM 37(5):134-140, 2020, doi:10.1109/MSP.2020.2996545. V (ar5iv). Supports: a network cannot beat a known optimal algorithm.
- R30 "The Neural Hype and Comparisons Against Weak Baselines", J. Lin, ACM SIGIR Forum 52(2):40-51, Dec 2018, https://cs.uwaterloo.ca/~jimmylin/publications/Lin_SIGIRForum2018.pdf. V. Supports: weak/untuned-baseline critique (information retrieval, not signal processing).
- R31 "From Multilayer Perceptron to GPT: A Reflection on Deep Learning Research for Wireless Physical Layer", Akrout, Mezghani, Hossain, Bellili, Heath, IEEE Commun. Mag. 62(7):34-41, 2024, doi:10.1109/MCOM.001.2300456. A (arXiv abstract). Supports: evaluation-practice critique.
- R32 "Physically constrained unfolded multi-dimensional OMP for large MIMO systems" (MOMPnet), Klaimi, Elvira, Mary, Le Magoarou, arXiv:2601.10771, 2026. A. Supports: unfolded OMP exists; no Newton step is mentioned in the abstract.


---

## SOURCE FILE: lit/when_dl_helps.md
(original path: paper/evidence/deep_research/lit/when_dl_helps.md)

# When do data-driven / hybrid estimators beat model-based gridless ones? (verified literature, 2026-10-15)

Every source in the table at the end was opened with WebFetch on 2026-10-15 (Crossref/OpenAlex record plus arXiv abstract or full text). Numbers below are quoted from those papers, not recomputed. "AO" means the abstract was all I could read, and it gives no numbers. "FT" means I read the full text (arXiv HTML or ar5iv).

**Bottom line.** In the verified papers, DL or hybrid estimators beat model-based ones in four situations. (i) The baseline does not model something real, such as coherent sources for plain subspace methods or unmodelled or large array errors. (ii) Sample-covariance methods break down because there are few snapshots or the SNR is low. (iii) The array is sub-sampled or hybrid, which makes classical estimators expensive or ill-posed. (iv) The comparison is runtime against convex or Bayesian gridless solvers. Against a gridless ML-type estimator that has the same model and information, the gain shrinks or disappears at adequate SNR or snapshot count [15][12][14]. **None of the papers found benchmarks against NOMP** [29]. Most baselines are grid MUSIC, l1-SVD, OMP or spatial smoothing. This matches our result that NOMP without a network equals the CNN-seeded hybrid under the nominal per-antenna gain/phase model. That model is a classical, self-calibratable parametric mismatch [32]: an unfolded pursuit learns it online [10], and self-calibration fixes it without data.

## (a) Array imperfections, mutual coupling, position errors
- Liu, Zhang, Yu [5] (FT not available) use a multitask autoencoder as spatial filters, followed by parallel one-vs-all grid classifiers. The abstract claims only "satisfying" generalization and imperfection adaptation. Per [9] and [6], its imperfections at full severity are gain ±0.2, phase ±30°, position ±0.2d and mutual coupling 0.3e^{j60°}. These are much larger than our 8° / 3 dB. The project's own audit (citations/audit_1.md C1-011) already narrowed this claim.
- TransDOA [6] (FT): DL models show "pronounced sensitivity to array imperfections", and a model trained on ideal data "fails on imperfect data". Under severe imperfection, TransDOA falls to roughly the level of classical methods on an ideal array. Transfer learning with 20 to 1000 calibration samples recovers part of the loss (Table III: 13.66 to 11.48, against about 23 for direct training; units not stated). On an ideal array at -5 dB with T=10, the RMSE is 9.65° against MUSIC 20.39°, Unity-ESPRIT 17.09° and l1-SVD 14.33°.
- Gao, Liu, Xiong [7] (AO): a standard DNN generalizes poorly when the test-time phase errors differ from the training ones. A magnitude-only DNN is "much more robust".
- mpNet [10] (FT) unfolds matching pursuit and learns the dictionary online without supervision. It corrects gain errors with σ_g = 0.15 or 0.3 and position errors with σ_p = 0.05λ or 0.1λ. Its error converges to that of OMP with the ideal, perfectly calibrated dictionary, whereas OMP with the nominal dictionary can be worse than LS. Small errors (σ_p = 0.03λ, σ_g = 0.09) already cost more than 10 dB of SNR. The baseline is grid OMP (A = 8N); no gridless estimator is compared.
- SubspaceNet [16] (FT): with sensor-spacing perturbations and steering-vector noise, the advantage grows with the mismatch, but results appear only as figures. SDOA-Net [8] (AO) claims to beat existing methods on imperfect arrays.
- **Verdict.** The gains are real when the imperfection is large, unmodelled by the baseline (nominal-manifold MUSIC or OMP), and the same at training and test time. They degrade when training and test conditions differ. No paper compares against a gridless estimator with gain/phase self-calibration, so the matched-information comparison is missing.

## (b) Unknown number of paths / model order
- DeepFreq [12] (FT; N=50, 1 to 10 sinusoids): the counting network beats AIC, MDL and SORTE except at very high SNR. Its frequency-error FNR beats PSnet by about 4 to 7 points, and only CBLasso matches it, at high SNR.
- ERNet/ECNet [13] (AO) beat AIC/MDL with few snapshots or low SNR. CovNet [14] (FT) is "significantly" more accurate than MDL and takes 2.6 s against 505.2 s per 1000 realizations.
- The CNN of [15] (FT) estimates K jointly with the angles. At -10 dB its confidence is 90%, 74% and 71% for K = 1, 2, 3. NeuPLSE [28] (FT) detects the model order correctly more than 90% of the time for L from 1 to 5.
- **Verdict.** The baselines are information criteria, never NOMP's CFAR or residual stopping rule [29]. A data-driven stopping rule is a plausible gain area, but nobody has tested it against a matched baseline.

## (c) Coherent and closely spaced sources
- SubspaceNet [16] (FT; N=8, T=100, 10 dB, coherent sources), RMSPE: ssn+RootMUSIC 0.20° against RootMUSIC 12.48° and spatial-smoothing RootMUSIC 1.01° for M=2. For M=4 the figures are 3.88°, 23.20° and 12.15°. With T=2 snapshots, ssn+RM reaches 1.89° against 8.27° for SPS+RM. DA-MUSIC [17] (AO) also estimates the number of coherent sources.
- Papageorgiou et al. [15] (FT; N=16, 1° grid):
  - At -10 dB, T=2000, Δθ=4.7°: CNN 0.31°, root-MUSIC 0.35°, MUSIC 5.01°.
  - At 0 dB, T=200, Δθ=2.11°: CNN 0.54°, l2,1-SVD 0.54°, root-MUSIC 11.17°.
  - At high SNR or large T, the grid methods, the CNN included, hit an error floor, and only gridless root-MUSIC reaches the CRLB.
- **Verdict.** These gains are over covariance or subspace methods. A single-snapshot ML-type greedy method such as NOMP is not hurt by coherence, so this is not an argument against NOMP.

## (d) 1-bit / low-resolution ADCs and phase shifters
- The evidence is thin, and all of it is abstract-only:
  - LISTA covariance recovery from dithered one-bit samples [18]: no numbers.
  - Unrolled majorization-minimization for one-bit single-snapshot sparse arrays [19]: accepted at IEEE JSTSP, no numbers.
  - DNN dequantization [20]: one-bit DOA "exceeds" two-bit performance.
  - DL-designed compressive beam alignment under low-resolution phase shifters [21]: beats random-phase compressed sensing.
- None compares against a gridless one-bit ML or NOMP with the same information. A known phase-shifter quantization is a deterministic, model-correctable error.

## (e) Phase noise
- I found no AoA/DOA paper that compares DL against gridless methods under oscillator phase noise. Closest: Verdecia-Peña et al. [22] (AO) train a CNN for mmWave channel estimation on modelled phase noise, IQ imbalance, CFO and PA nonlinearity, and test it on hardware; the abstract gives no baseline numbers. Static array phase errors are covered in [7]. This is a gap, and therefore an opportunity.

## (f) Near-field
- SDL-LISTA [23] (AO) beats LISTA with 10 times fewer dictionary atoms. Unfolded UAMP-SBL for wideband THz near-field beam split [24] (AO) claims qualitative gains only. Both baselines are grid or compressed-sensing methods. A 16-element mmWave ULA is far-field at practical ranges, so near-field is not a framing for this paper.

## (g) Deep unfolding / unrolling
- LISTA [25] reaches the same error as coordinate descent with about 10 times less computation, and can also initialize exact solvers.
- LAMP [26] (FT; i.i.d. Gaussian, N=500, M=250): reaching about -34 dB NMSE takes AMP 25 iterations, tied LISTA 15 layers and tied LAMP about 7 layers. Untied LAMP with 10 layers comes within about 0.5 dB of the support oracle.
- LDAMP [27] (FT): 64-antenna lens mmWave array, 4-path channel. It beats SD, SCAMPI and D-AMP and converges in 5 layers. The text gives no numbers and does not say whether the angles are on or off the grid.
- NeuPLSE [28] (FT; TSP 2026) is a DFT initialization followed by learnable gradient-step frequency refinement and LMMSE amplitudes. It stays close to the CRLB, like VALSE. In 1-D sparse runs with N=128 it takes 5.15 ms against VALSE 273.18 ms, ANM-Net 10.90 ms and OMP 2.58 ms. NOMP is not a baseline.
- I found no paper that unfolds NOMP itself. NeuPLSE notes that existing off-grid unfolded methods approximate ANM and lose accuracy.

## (h) Latency and complexity
- DeepFreq takes 42 ms against 1.71 s for CBLasso per signal [12]. Barthelme's network takes 5.4 s against 127.2 s for SSR per 1000 runs [14]. NeuPLSE is about 53 times faster than VALSE but about 2 times slower than OMP [28]. [30] claims DOA "without additional complexity" (AO).
- **Verdict.** Speed wins against convex, Bayesian or grid-search solvers, not against greedy OMP or NOMP. NOMP measures about 10 ms per scene on our CPU.

## (i) Learned initialization + model-based refinement
- Barthelme and Utschick [14] (FT) refine a network estimate with gradient steps on the likelihood:
  - At SNR ≥ 10 dB, on the best 90% of runs, the hybrid "almost" reaches genie ML. The network mainly removes outliers.
  - The gain is concentrated at low snapshot counts. At N=1000, and for a fully sampled array, the gap to SSR almost vanishes.
- Deep-MLE [31] (AO; single snapshot, up to 4 targets) beats both pure ML and pure NN. NeuPLSE [28] and LISTA used as a warm start [25] follow the same pattern.
- **Verdict.** The hybrid's value is in the quality of the initialization, which means fewer outliers, not in asymptotic accuracy. When the classical initialization (NOMP's oversampled-DFT greedy step) is already good under the true model, a learned seed adds nothing, which is what we observe.

## Framing references
- **Shlezinger et al. [1]:** hybrids pay off with partial domain knowledge and limited data, because classical models are sensitive to inaccuracies. **Monga et al. [2]:** unrolling gives interpretable, efficient networks that train on datasets of reasonable size.
- **Surveys:** Ge et al. [3] review 25 DL-DOA papers (metrics, SNR, snapshots, number of sources). Grumiaux et al. [4] survey acoustic localization. **Warning:** Zheng et al., TCCN 2024 [33], is a method paper, not a survey.

## Defensible journal framings for "CNN heatmap + model-based refinement + self-calibration"
1. **Strong-baseline re-evaluation (the main framing, matching DECISIONS P-A).** Claim: under the nominal per-antenna gain/phase model, NOMP without a network and with the same information equals CNN-seeded hybrids and beats the heatmap U-Net. [15][12][14] show that DL gains vanish against matched gridless or ML estimators. Experiment: the existing E13 paired bootstrap over 51 banks, plus Pd against wall-clock time on identical hardware.
2. **Where the network earns its place: impairments outside the self-calibratable model.** Experiment: paired Pd (hybrid minus NOMP+selfcal) against impairment level for several impairments, using the [5] magnitudes:
   - mutual coupling (0.3e^{j60°});
   - element position errors (±0.2d);
   - gain errors beyond the training range (gain_g4_snr15 is the only bank in RESULTS_NEW §1.2 where the hybrid leads);
   - phase drifting within a scene (phase noise);
   - 2- to 3-bit phase-shifter quantization of W and F.

   Make a claim only where the paired interval excludes 0. Support: [6][7][10].
3. **Unknown L.** Replace the known L with a network count from the heatmap, and compare it against NOMP's CFAR/residual stopping and against MDL. Experiment: new variable-L banks (none exist yet, per RESULTS_NEW §1), scored on count accuracy and strict Pd. Support: [12][13][14][15].
4. **Fixed-latency, compute-matched estimator.** This is defensible only if the heat seed lets the decoder run fewer Newton or cyclic passes, or a fixed-depth unrolled decoder. Experiment: a Pd-against-FLOPs (or wall-clock) Pareto plot with NOMP's oversampling and refinement counts reduced. Support: [25][26][28]. Caveat: [28] is slower than OMP.
5. **Outlier and tail robustness.** Experiment: strict Pd, P(error > 1°) and worst-decile error on the sep_{1,2,3}deg and tail_snr{-25,-20} banks. Claim only where the paired interval is above 0. Support: [14] (the network mainly removes outliers) and [15] (close spacing at low SNR). In every framing, cite [32] as the origin of gain/phase self-calibration and do not claim it as new.

## References
| # | Title | Authors | Venue, year | DOI / URL | Verified | Claim supported |
|---|---|---|---|---|---|---|
| 1 | Model-Based Deep Learning | N. Shlezinger, J. Whang, Y. C. Eldar, A. G. Dimakis | Proc. IEEE 111(5):465-499, 2023 | 10.1109/JPROC.2023.3247480; arXiv 2012.08405 | yes (Crossref + arXiv abstract) | hybrids help with partial knowledge and limited data; classical models sensitive to inaccuracy |
| 2 | Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing | V. Monga, Y. Li, Y. C. Eldar | IEEE SPM 38(2):18-44, 2021 | 10.1109/MSP.2020.3016905; arXiv 1912.10557 | yes (Crossref + arXiv abstract) | unrolling: interpretable, efficient, reasonable-size training data |
| 3 | Deep Learning Approach in DOA Estimation: A Systematic Literature Review | S. Ge, K. Li, S. N. M. Rum | Mobile Inf. Syst., 2021 | 10.1155/2021/6392875 | yes (OpenAlex abstract) | DL-DOA survey (25 papers) |
| 4 | A survey of sound source localization with deep learning methods | P.-A. Grumiaux, S. Kitić, L. Girin, A. Guérin | JASA, 2022 | 10.1121/10.0011809 | yes (OpenAlex abstract) | DL localization survey (acoustic) |
| 5 | Direction-of-Arrival Estimation Based on Deep Neural Networks With Robustness to Array Imperfections | Z.-M. Liu, C. Zhang, P. S. Yu | IEEE TAP 66(12):7315-7327, 2018 | 10.1109/TAP.2018.2874430 | yes (Crossref + S2 abstract; magnitudes via [6],[9]) | DNN designed for imperfections; no numbers in abstract |
| 6 | TransDOA: Calibrating Array Imperfections via Transformer-based Transfer Learning | B. Zhou, K. Xu, Y. Quan, M. Xing | arXiv 2504.13394, 2025 | arxiv.org/abs/2504.13394 | yes (FT) | DL sensitive to imperfections; few-shot calibration; RMSE numbers |
| 7 | Robust DOA Estimation Based on DNNs in Presence of Array Phase Errors | X. Gao, A. Liu, Y. Xiong | SSPD 2022 | 10.1109/SSPD54131.2022.9896221 | yes (repository abstract) | DNN generalizes poorly under unseen phase errors |
| 8 | SDOA-Net: An Efficient DL-Based DOA Estimation Network for Imperfect Array | P. Chen, Z. Chen, L. Liu, Y. Chen, X. Wang | IEEE TIM 2024 (per arXiv) | arXiv 2203.10231 | partial (arXiv abstract; journal DOI not checked) | DL for imperfect arrays (qualitative) |
| 9 | Deep Autoencoders for DOA Estimation of Coherent Sources using Imperfect Antenna Array | A. M. Ahmed, O. Eissa, A. Sezgin | arXiv 2005.02728, 2020 | arxiv.org/abs/2005.02728 | yes (FT) | imperfection magnitudes of [5]; [5] ignores coherence |
| 10 | mpNet: Variable Depth Unfolded Neural Network for Massive MIMO Channel Estimation | T. Yassine, L. Le Magoarou | IEEE TWC 21(7):5703-5714, 2022 | 10.1109/TWC.2022.3142737 | yes (Crossref + FT) | unfolded MP learns gain/position errors online, near ideal-dictionary OMP |
| 11 | Online unsupervised deep unfolding for MIMO channel estimation | L. Le Magoarou, S. Paquelet | arXiv 2004.14615, 2020/21 | arxiv.org/abs/2004.14615 | yes (arXiv abstract) | precursor of [10] |
| 12 | Data-driven Estimation of Sinusoid Frequencies (DeepFreq) | G. Izacard, S. Mohan, C. Fernandez-Granda | NeurIPS 32, 2019 | arXiv 1906.00823; papers.nips.cc/paper/8756 | yes (FT) | counting beats AIC/MDL/SORTE; CBLasso matches at high SNR; 42 ms vs 1.71 s |
| 13 | Model-Aided Deep Neural Network for Source Number Detection | Y. Yang, F. Gao, C. Qian, G. Liao | IEEE SPL 27:91-95, 2020 | 10.1109/LSP.2019.2957673 | yes (Crossref + arXiv abstract) | beats AIC/MDL at low SNR / few snapshots |
| 14 | A Machine Learning Approach to DoA Estimation and Model Order Selection for Antenna Arrays With Subarray Sampling | A. Barthelme, W. Utschick | IEEE TSP 69:3075-3087, 2021 | 10.1109/TSP.2021.3081047 | yes (Crossref + FT) | NN + likelihood gradient steps; gains vanish at many snapshots; runtimes |
| 15 | Deep Networks for Direction-of-Arrival Estimation in Low SNR | G. K. Papageorgiou, M. Sellathurai, Y. C. Eldar | IEEE TSP 69:3714-3729, 2021 | 10.1109/TSP.2021.3089927 | yes (Crossref + FT) | low-SNR / close-spacing gains; only root-MUSIC reaches CRLB at high SNR |
| 16 | SubspaceNet: Deep Learning-Aided Subspace Methods for DoA Estimation | D. H. Shmuel, J. P. Merkofer, G. Revach, R. J. G. van Sloun, N. Shlezinger | IEEE TVT 74(3):4962-4976, 2025 | 10.1109/TVT.2024.3496119 | yes (Crossref + FT) | coherent / few-snapshot RMSPE tables |
| 17 | DA-MUSIC: Data-Driven DoA Estimation via Deep Augmented MUSIC Algorithm | J. P. Merkofer, G. Revach, N. Shlezinger, T. Routtenberg, R. J. G. van Sloun | IEEE TVT 73(2):2771-2785, 2024 | 10.1109/TVT.2023.3320360 | yes (OpenAlex + arXiv abstract) | coherent sources and their count |
| 18 | Deep Learning-Enabled One-Bit DoA Estimation | F. Yeganegi, A. Eamaz, T. Esmaeilbeig, M. Soltanalian | arXiv 2405.09712, 2024 | arxiv.org/abs/2405.09712 | yes (abstract) | LISTA for one-bit covariance (no numbers) |
| 19 | Model-Based Learning for DOA Estimation with One-Bit Single-Snapshot Sparse Arrays | Y. Hu, S. Sun, Y. D. Zhang | arXiv 2502.17473 (accepted IEEE JSTSP per arXiv) | arxiv.org/abs/2502.17473 | yes (abstract) | unrolled MM, one-bit off-grid (no numbers) |
| 20 | Deep Neural Network-Based Quantized Signal Reconstruction for DOA Estimation | W. Han, P. Chen, Z. Cao | arXiv 2005.01102, 2020 | arxiv.org/abs/2005.01102 | yes (abstract) | 1-bit + DNN exceeds 2-bit |
| 21 | Deep Learning-based Compressive Beam Alignment in mmWave Vehicular Systems | Y. Wang, N. J. Myers, N. González-Prelcic, R. W. Heath Jr. | arXiv 2103.00125, 2021 | arxiv.org/abs/2103.00125 | yes (abstract) | DL CS design with low-res phase shifters beats random CS |
| 22 | Enhancing mmWave Channel Estimation: ... Modeled PHY Impairments Incorporated in DL Training | R. Verdecia-Peña, R. Oliveira, J. I. Alonso | IEEE OJCOMS, 2024 | 10.1109/OJCOMS.2024.3421519 | yes (OpenAlex abstract) | CNN trained with phase noise/IQI/CFO/PA (no baseline numbers) |
| 23 | Near-Field Channel Estimation for Extremely Large-Scale Array Communications: A model-based deep learning approach | X. Zhang, Z. Wang, H. Zhang, L. Yang | arXiv 2211.15440, 2022 | arxiv.org/abs/2211.15440 | yes (abstract) | SDL-LISTA, 10x fewer atoms |
| 24 | Deep Unfolding-Based Channel Estimation for Wideband THz Near-Field Massive MIMO Systems | J. Gao, X. Cheng, G. Y. Li | arXiv 2308.13381, 2023/24 | arxiv.org/abs/2308.13381 | yes (abstract) | unfolded UAMP-SBL near-field (qualitative) |
| 25 | Learning Fast Approximations of Sparse Coding (LISTA) | K. Gregor, Y. LeCun | ICML 2010, pp. 399-406 | mlanthology.org/icml/2010/gregor2010icml-learning | yes (proceedings abstract) | ~10x less computation; can initialize exact solvers |
| 26 | AMP-Inspired Deep Networks for Sparse Linear Inverse Problems | M. Borgerding, P. Schniter, S. Rangan | IEEE TSP 65(16):4293-4308, 2017 | 10.1109/TSP.2017.2708040 | yes (Crossref + FT, partial) | LAMP 7 layers vs AMP 25 iterations |
| 27 | Deep Learning-Based Channel Estimation for Beamspace mmWave Massive MIMO Systems (LDAMP) | H. He, C.-K. Wen, S. Jin, G. Y. Li | IEEE WCL 7(5):852-855, 2018 | 10.1109/LWC.2018.2832128 | yes (Crossref + FT) | learned D-AMP beats CS baselines (figures only) |
| 28 | Low-Complexity Neural Pursuit for Line Spectral Estimation (NeuPLSE) | C. Liu, W. Jiang, X. Yuan | IEEE TSP 74:3317-3332, 2026 (per arXiv) | arXiv 2609.22731 | yes (FT; journal DOI not checked) | near-CRLB; runtime vs VALSE/OMP; no NOMP baseline |
| 29 | Newtonized Orthogonal Matching Pursuit: Frequency Estimation Over the Continuum | B. Mamandipoor, D. Ramasamy, U. Madhow | IEEE TSP 64(19):5066-5081, 2016 | 10.1109/TSP.2016.2580523 | yes (Crossref + arXiv abstract) | NOMP near-CRB, CFAR stopping |
| 30 | Deep Learning for Super-Resolution Channel Estimation and DOA Estimation Based Massive MIMO System | H. Huang, J. Yang, H. Huang, Y. Song, G. Gui | IEEE TVT 67(9):8549-8560, 2018 | 10.1109/TVT.2018.2851783 | yes (Crossref + OpenAlex abstract) | DL DOA "without additional complexity" (no numbers) |
| 31 | Deep-MLE: Fusion between a Neural Network and MLE for a Single Snapshot DOA Estimation | M. L. Lima de Oliveira, M. J. G. Bekooij | ICASSP 2022, pp. 3673-3677 | 10.1109/ICASSP43922.2022.9747692 | yes (repository abstract) | NN init + MLE correction beats either alone |
| 32 | Eigenstructure methods for direction finding with sensor gain and phase uncertainties | A. J. Weiss, B. Friedlander | Circuits Syst. Signal Process. 9(3):271-300, 1990 | 10.1007/BF01201215 | partial (Crossref metadata only) | classical gain/phase self-calibration lineage |
| 33 | Deep Learning-Based DOA Estimation | S. Zheng et al. | IEEE TCCN 10(3):819-835, 2024 | 10.1109/TCCN.2024.3360527 | yes (Crossref; type per project audit C1-010) | method paper, NOT a survey |


---

## SOURCE FILE: unfolded_v2/lit/unfolding_survey.md
(original path: paper/evidence/deep_research/unfolded_v2/lit/unfolding_survey.md)

# How can an unfolded / learned decoder beat a converged ML-type greedy estimator (NOMP)? Verified literature survey

Saved 2026-10-16 (unfolded_v2/lit). Scope: the IABR-Net decoder, which is **unfolded from NOMP (Mamandipoor et al. 2016)**. The current version (lurd.pt, 4,803 parameters) learned a step that correlates 0.91-0.92 with the clipped Newton step, and it ties or loses to NOMP on the official bank (-0.0073*).

**How sources were checked.** Every source in Section 9 was opened with WebFetch on 2026-10-16. I read either the bibliographic record (Crossref, OpenAlex or the publisher/repository page) or the arXiv abstract, and usually also the arXiv/ar5iv full text. Column "Read" in the table says which. Numbers below are quoted from those pages; I recomputed nothing. Statements marked **INFERENCE** are mine, not the papers'. Project numbers come from `../../verify/REPORT.md`, `../../RESULTS_SUMMARY.md` and `../../finetune/adversarial/` (s3_adc_test.log, s6_latency.json), and are quoted, not re-run. `oracle_select.*` in this folder comes from an earlier, interrupted attempt. This survey does not use it.

---

## 0. Bottom line

1. **No source I found shows a learned or unfolded estimator beating a converged ML estimator on correctly specified data unless it uses extra information.** That information is either a prior (the training distribution) or a different decision rule. Where a learned method is compared with a converged, near-optimal classical method, it matches it:
   - learned VAMP recovers VAMP's own parameters [15];
   - DetNet never beats the sphere decoder [30];
   - SBRI-X-Net is comparable to its iterative algorithm at low SNR [35];
   - the DNN of Bialer et al. "attains" ML [6];
   - ALISTA's analytic weights are as good as learned ones [16].

   The lurd finding (the MLP re-learned Newton) is the expected result, not a failure of training.
2. **The low-SNR gap to NOMP is a threshold (outlier) effect of the ML objective** [1-3]. Local analysis (CRB, Taylor expansion) does not capture it. The project's own diagnosis agrees. At -10 dB, NOMP misses at least one component in 998 scenes. The oracle-seeded solution is all-correct in 55 of them, and in **0** of those 55 does it fit the data better than NOMP's solution. A better step rule or a better start cannot fix this; only a different objective or decision rule can.
3. **Four mechanisms in the literature give a real gain over converged ML/greedy methods:**
   - (a) a **Bayesian objective**: a prior, or the amplitude prior marginalised, as in VALSE [11], GMM-CME [12], score-based posterior sampling [13] and MAP chains [8]. The gain comes from the training prior and disappears when the prior is wrong [10].
   - (b) **Misspecification correction**: learning the dictionary or the impairments (mpNet [22], SubspaceNet [23]).
   - (c) **Search and selection over several hypotheses**, including a lower-than-ML threshold from a biased re-estimation plus a likelihood check [4], multipath matching pursuit [24], and learned model-order selection [7, 26].
   - (d) **The same accuracy for less compute**: LISTA's 10x [14], NeuPLSE versus VALSE (VALSE needs 137x the multiplications) [21], LDAMP versus BM3D-AMP (up to over 50x faster in the abstract, 7-60x in the tables) [18].
4. **The metric matters.** Paper-style Pd counts components with |error| <= 1 deg, so it is a per-component **hit-or-miss cost**. The Bayes rule for a hit-or-miss cost maximises the posterior mass in the window. For a vector parameter scored component by component, the rule maximises each **marginal** posterior, not the joint likelihood [37]. NOMP maximises the deterministic (conditional) likelihood. That is a different rule, and at low SNR the two can disagree.
5. **For 1-2-bit ADCs the strongest classical baseline is already a quantisation-aware NOMP (GNOMP) [33]** or the project's multi-start quantiser-likelihood ML. Unfolded one-bit methods match their iterative parents and do not beat them [35]. LoRD-Net beats a 700-iteration nML only by also learning a surrogate system model, without CSI [36]. The open headroom is the gap between ML from the true angles and multi-start ML: 0.626 vs 0.540 at 1-bit/15 dB and 0.439 vs 0.275 at 1-bit/0 dB. That headroom is again in the objective and the decision rule, not the search.

---

## 1. Threshold effect and estimators that beat ML there

| # | Work | What is learned / what changes | Classical comparison | Gain and conditions | Converged ML baseline? |
|---|---|---|---|---|---|
| [1] | Athley, TSP 2005 | Analysis, nothing learned | Deterministic and stochastic ML, single and multiple sources | Outliers cause the threshold. The CRB and asymptotic analysis miss it. For one source and one snapshot, ML is **not efficient even at high SNR** because of outliers. | n/a (analyses ML itself) |
| [2] | Athley, Asilomar 2002 | Analysis | Deterministic ML, multiple sources | A global, non-local analysis predicts ML MSE in the threshold region. | n/a |
| [3] | Richmond, TIT 2006 | Analysis (method of interval errors) | ML with estimated coloured noise | Pairwise error probabilities with a union bound predict the threshold-region MSE "with remarkable accuracy". | n/a |
| [4] | Vishnu & Ramalingam, arXiv 2020 | Classical. ESPRIT, then zero-padded ESPRIT-AC (biased, lower variance), a SNR-minus-threshold test, re-estimation of 2 sinusoids and gradient descent, **accepted only if the likelihood cost decreases** | MLE (coarse grid plus local refinement) | Threshold lower than MLE by about 10 dB (2 sinusoids, N=25, spacing 0.02 < 1/N), about 4 dB (3 sinusoids) and about 2 dB (DOA, M=10, 10 snapshots). | **No**. For p=4-5 the "ML" reference was shown not to be the global optimum (they found lower-cost solutions). Part of the gain is ML *search* failure. |
| [5] | Zhang, Shi, Gu, TSP 2023 | A Ziv-Zakai (Bayesian) bound for several DOAs, with an order-statistics prior | CRB | The ZZB stays valid in the a-priori (low-SNR) region, where the CRB is loose. | n/a (bound) |
| [6] | Bialer, Garnett, Tirer, ICASSP 2019 | A fully connected DNN (16-element ULA, one snapshot) that outputs the source count (1-4) and angles | ML only for 2 equal-gain sources over a 20 deg field of view; AP/MUSIC/OMP for 4 sources | DNN "attains" ML RMSE over a broad SNR range. **Parity, no gain over ML anywhere.** | Grid ML (2 sources only) |
| [7] | Barthelme & Utschick, TSP 2021 | MCENet (DoAs) and CovNet (model order, cross-entropy). Hybrid = NN start, then block-coordinate ascent on the **stochastic ML** likelihood until the change is < 1e-6 | GLS, SSR, SSR-iter, MVDR, MDL; "genie ML" (local SML from the true DoAs) as reference | Hybrid MCENet has **fewer outliers** than the model-based methods and "almost achieves" genie ML at >= 10 dB on the best 90% of realisations. Outliers dominate the gap over all realisations. CovNet beats MDL at few snapshots (2.6 s vs 505 s). | No converged global ML. The genie is local ML from the truth, like the project's oracle-seeded decoder. |
| [8] | Barthelme & Utschick, ChainNet, arXiv 2021/22 | A chain of grid classifiers (cross-entropy), one stage per source, interpreted as an approximation of **successive MAP** | SPICE, MUSIC, MCENet, BRClaNet, GramNet, each with or without likelihood refinement; genie ML | With refinement it is the only method that reaches genie ML (L=2). For L=3 it reaches genie ML in about 99% of realisations (N=10, 20 dB). About 1% outliers vs MUSIC's 10% (fully sampled, L=3, >= 10 dB). | Genie ML only |
| [9] | Lima de Oliveira & Bekooij, ICASSP 2022 (Deep-MLE) | A 1-D ResNet gives estimates for up to 4 targets, then MLE partially corrects them (single snapshot, MRA radar) | Pure MLE, pure NN | "Better" than either (repository abstract, no numbers). | Not stated |
| [10] | Diskin, Eldar, Wiesel, TSP 2023 | MSE-trained networks approximate the **MMSE estimator under the training prior** and are biased for individual parameter values. A bias-constrained loss (BCE) recovers an MVUE. | MLE, CRB | In distribution, the MSE-trained net has the best MSE. **Under a shifted prior it "significantly deteriorates"**, while BCE stays near the CRB. In SNR estimation the MSE net is unstable at low SNR, while BCE and the MLE are robust. | MLE where available |
| [11] | Badiu, Hansen, Fleury, TSP 2017 (VALSE) | Not learned. Variational Bayes with a Bernoulli-Gaussian amplitude prior and von Mises frequency posteriors (a von Mises prior can encode prior knowledge) | AST, GLS, EMaC, RAM | Beats them "at all SNR values". Near the CRB at >= 10 dB. Estimates the model order. | NOMP not compared |
| [12] | Koller, Fesl, Turan, Utschick, TSP 2022 | A GMM fitted to channel samples gives a closed-form conditional-mean estimator | Optimal CME (provably approached as the number of components grows) | MSE-optimal in the limit. A learned *prior*, not learned steps. | n/a |

**Lessons for this decoder (INFERENCE):**
- The only verified ways to beat ML at low SNR are a prior/Bayesian objective ([10], [11], [12], [8]) and multi-hypothesis checks against the likelihood ([4]).
- [10] warns that a gain obtained through the prior is a gain *on the benchmark's prior*. It must be reported as such and stress-tested off-prior (the project's sep_* and L != 3 banks).
- [7] and [8] show that hybrids reduce outliers relative to *practical* model-based methods. Their reference, like ours, is local ML from the truth, so they never claim to beat a converged ML.

## 2. Unfolding that learns the objective, prior or score (not only the step)

| # | Work | What is learned | Beats | By how much / conditions | Baseline converged? |
|---|---|---|---|---|---|
| [14] | Gregor & LeCun, ICML 2010 (LISTA) | Matrices and thresholds of ISTA / coordinate descent | ISTA / CoD at equal depth | Same error with about 1/10 the computation | Speed gain, not accuracy at convergence |
| [15] | Borgerding, Schniter, Rangan, TSP 2017 (LAMP / LVAMP) | Linear transforms and shrinkage functions, with Onsager correction kept | LISTA; AMP/VAMP | LAMP improves on LISTA. **For i.i.d. signals the parameters LVAMP learns coincide with VAMP's prescribed ones.** | Yes, and learning adds nothing once the classical algorithm is already Bayes-matched |
| [16] | Liu, Chen, Wang, Yin, ICLR 2019 (ALISTA) | Only step sizes and thresholds; weights computed analytically by coherence minimisation | LISTA | Comparable to LISTA, so the learned matrices were unnecessary | n/a |
| [18] | Metzler, Mousavi, Baraniuk, NeurIPS 2017 (LDAMP) | A DnCNN **denoiser = learned prior** inside D-AMP. The noise level sigma_hat = norm(z)/sqrt(m) selects the denoiser trained for that noise range. | BM3D-AMP, NLR-CS | +0.6 dB PSNR (Gaussian measurements), +1.4-1.5 dB (coded diffraction), 7-60x faster | The classical algorithm uses a hand-made prior (BM3D), so the gain is a better prior |
| [19] | Venkatakrishnan, Bouman, Wohlberg, GlobalSIP 2013 (Plug-and-Play) | Not learned. The proximal step of the prior inside ADMM is replaced by any denoiser | (framework) | Lets denoisers with no explicit optimisation formulation act as priors | n/a |
| [20] | Zhang et al., TPAMI 2022 (DPIR) | DRUNet denoiser with a **noise-level map input** (one network for all noise levels). In HQS, sigma_k decreases log-uniformly from 49 to the true noise level. | Model-based methods (EPLL etc.) | Example: 30.11 vs 20.82 dB (EPLL), deblurring on *Leaves* | The prior is the difference |
| [13] | Arvinte & Tamir, TWC 2023 | A score-based generative prior on MIMO channels, trained once; **posterior sampling** by annealed Langevin dynamics | Lasso, EM-GM-AMP, fsAD (atomic norm), WGAN, L-DAMP, regularised-pseudo-inverse "ML" | At least 3 dB NMSE better in distribution (-5 to 30 dB). At very low SNR, ML/Lasso/EM-GM-AMP are competitive. Under distribution shift, CS methods are more robust (error floor when trained on CDL-B and tested on CDL-A). | Gain comes from the prior and is fragile off-prior |
| [21] | Liu, Jiang, Yuan, TSP 2026 (NeuPLSE) | Fixed DFT initialiser; T unfolded gradient layers with learned step sizes and learned residual-mixing scalars; selection, regeneration and fusion for model order | OMP, VALSE, Superfast, ADMM-Net, ANM-Net, UNet | Close to the CRLB like VALSE, "more robust at low SNR". VALSE needs 137x the multiplications (1-D sparse; 5.15 vs 273.18 ms) | **NOMP not compared**; minimum spacing 15 deg in the sparse scenes |
| [22] | Yassine & Le Magoarou, TWC 2022 (mpNet) | The **dictionary** (initialised with nominal steering vectors), online and unsupervised | OMP with the nominal dictionary, LS | Approaches OMP with the *ideal* dictionary. Recovers after antenna damage, where OMP does not. | Gain comes only from model mismatch |
| [23] | Shmuel et al., TVT 2025 (SubspaceNet) | A surrogate covariance (a learned *input to* MUSIC / root-MUSIC) | MUSIC family, CNN, DA-MUSIC | Coherent sources, few snapshots, low SNR, array mismatch | Changes the objective's input, not the step |

**Lessons (INFERENCE):** unfolding beats its parent algorithm in three cases: (i) the parent's prior/denoiser was hand-made and weaker ([18], [20], [13]); (ii) the parent's model was wrong ([22], [23]); (iii) the comparison is at equal compute ([14], [21]). Case (i) is the only one available on the ideal official bank. It requires a prior over path configurations: the separation, the gain distribution, L=3. [13] and [10] show the gain shrinks or reverses under distribution shift.

## 3. Multiple hypotheses, learned model selection, stopping

| # | Work | Mechanism | Result |
|---|---|---|---|
| [24] | Kwon, Wang, Shim, TIT 2014 (MMP) | Tree search. Each candidate support spawns L children; the **final candidate is chosen by smallest residual**; a depth-first variant caps the number of candidates (N_max = 1 gives OMP). | MSE approaches oracle LS as SNR grows while single-path greedy methods saturate. Lower miss and false-alarm rates. MMP-DF is about 100x faster than breadth-first MMP. |
| [4] | Vishnu & Ramalingam 2020 | Alternative hypothesis (biased re-estimate) **accepted only if the likelihood improves** | 2-10 dB lower threshold than their (not always converged) MLE |
| [25] | Xu, Zhu, Fang, Zhang, Xu, arXiv 2022 (NOMP-CFAR) | NOMP proposes candidates; a CFAR test prunes the least likely; Newton refinement | CFAR without knowing the noise variance; about 1 dB loss vs NOMP with known variance (Pfa 1e-2, Pd 0.8) |
| [7] | Barthelme & Utschick 2021 | CovNet chooses the model order (cross-entropy) | Clearly more accurate than MDL at few snapshots; about 200x faster |
| [26] | Yang, Gao, Qian, Liao, SPL 2020 | Networks on covariance eigenvalues (regression ERNet, classification ECNet) | Beat AIC/MDL at low SNR and few snapshots |
| [27] | Izacard, Mohan, Fernandez-Granda, NeurIPS 2019 (DeepFreq) | Learned frequency representation plus a counting CNN | Lowest false-negative rate at low-to-middle SNR; CBLasso equal only at high SNR (1.71 s vs 42 ms). Training data had minimum separation >= 1/N; the paper does not test whether the net depends on it. |
| [8] | ChainNet | Successive MAP classification over a grid (posterior-like softmax) | See Section 1 |
| [28] | Chen, Dai, Li, Gao, Song, ICML 2020 | Unfolded network plus a **learned stopping policy** (variational; oracle stage, then imitation stage) | Better accuracy and inference efficiency than fixed-depth unfolding (the PMLR abstract gives no numbers) |

**Lessons (INFERENCE):** NOMP already keeps a single hypothesis with a likelihood (residual) acceptance rule. Its decision rule is "smallest residual". The project's min-residual oracle shows that selecting by residual gains only +0.0051. A multi-hypothesis decoder therefore helps only if **its selection score differs from the residual**: a posterior score with a prior or Occam/curvature terms, or a learned classifier as in [8]. On the official bank L=3 is given to every decoder, so model-order learning ([7], [26], [27], [25]) is not an accuracy lever there. It matters only for the L != 3 / L-unknown banks, and as a latency lever ([28], [22]).

## 4. Adaptive unfolding (SNR, impairment, bits, depth)

| # | Work | Conditioning | Result |
|---|---|---|---|
| [17] | Chen, Liu, Wang, Yin, NeurIPS 2021 (HyperLISTA) | Layer parameters computed **adaptively from earlier layers**, plus momentum; training is reduced to 3 hyperparameters | About the same as state-of-the-art LISTA in distribution; **better on unseen distributions** (sparsity, magnitudes) |
| [29] | Goutay, Ait Aoudia, Hoydis, SPAWC 2020 (HyperMIMO) | A hypernetwork takes R from the QR decomposition of H **and the noise std sigma**, and outputs the weights and per-iteration noise-variance estimates of an unfolded MMNet | About 0.65 dB behind MMNet retrained per channel; 1.85 dB ahead of OAMPNet and 2.85 dB ahead of LMMSE (SER 1e-3, 12x6, QPSK). The ML detector is shown as a reference and is not beaten. |
| [18] | LDAMP | sigma_hat from the residual selects the denoiser for that noise range | The authors attribute a small gap to the discretisation |
| [20] | DPIR | A noise-level map input plus a decreasing sigma_k schedule (annealing) | One denoiser for all noise levels and all iterations |
| [22] | mpNet | **Variable depth**: stop when norm(r)^2 <= sigma_tilde^2 * N (SC2; noise variance assumed known) | Under varying SNR, the adaptive version clearly beats fixed-depth versions |
| [28] | Learning to stop | Learned per-input depth | See Section 3 |
| [30] | Samuel, Diskin, Wiesel, TSP 2019 (DetNet) | Unfolded projected gradient, **one network for a whole distribution of channels** (and SNR) | Comparable to SDR/AMP, better than both for 16-QAM/8-PSK, **never better than the sphere decoder (ML)**. Fastest when batched. |

**Lessons (INFERENCE):** conditioning on the noise level is standard and cheap ([18], [20], [29]). It fits two known weaknesses in this project: (a) quantiser-likelihood ML loses 0.04-0.07 when its assumed SNR is off by 5 dB; (b) the default self-calibration gate shuts off under large impairments. Adaptivity gives robustness across conditions. None of these papers shows it beating a matched, converged ML at a fixed condition.

## 5. Quantisation-aware estimation and unfolding

| # | Work | Likelihood / what is learned | Result | Converged baseline? |
|---|---|---|---|---|
| [31] | Rangan, ISIT 2011 (GAMP) | Arbitrary componentwise output channel (quantisation fits this), approximate BP, state evolution | General framework | n/a |
| [32] | Mo, Schniter, Heath, TSP 2018 | EM-GM-GAMP / EM-VAMP with an exact cell-probability likelihood; **EM learns the Bernoulli-Gaussian-mixture prior** | Better than LS, ALMMSE, SPGL1 and QIHT with few bits; SPGL1 catches up only above about 7 bits | Prior learned by EM, not by a network |
| [34] | Zhu, Zhang, Meng, China Commun. 2021 (VALSE-EP) | VALSE plus expectation propagation: the quantised model becomes a sequence of pseudo-unquantised models with heteroscedastic noise | Close to the CRB; gridless; estimates the model order | n/a |
| [33] | Zhu, Zhang, Zhang, Fang, Qu, IEEE TAES 2026 (**GNOMP**) | NOMP with a **probit cell-probability log-likelihood**, Rao-test detection on an FFT grid, Newton on the quantised likelihood, CFAR stopping; a variant handles unknown sigma^2 | Detection SNR loss vs unquantised: 4.8 dB (1-bit), 2.3 dB (2-bit), 0.9 dB (3-bit). About 1 dB better than 1bMMRELAX; better detection than MVALSE-EP; 1.7 s vs 12.8 s (MVALSE-EP). Unknown sigma^2 costs about 3.5-4x the runtime. | This is the *classical* quantisation-consistent NOMP the project already uses as a baseline |
| [35] | Hu, Sun, Zhang, IEEE JSTSP (accepted per arXiv 2502.17473) | MAP with a Laplacian sparsity prior and a logistic one-bit likelihood; MM iterations unrolled (CNN layers replace the matrix inversion; FC layers predict the off-grid gaps) | SBRI-X-Net: RMSE **comparable to SBRI-X at 0-15 dB**, slightly lower at 20-50 dB; generalises to 35-50 dB outside the 0-30 dB training range | Matches its parent at low SNR |
| [36] | Khobahi, Shlezinger, Soltanalian, Eldar, TSP 2021 (LoRD-Net) | Gradient steps on the relaxed one-bit ML (Q-function) with a learned **positive-definite preconditioner** per layer and a learned surrogate system model; about 2.5k parameters | Beats nML **(given perfect CSI, 700 iterations) with no CSI and 30 layers**; BER 1e-2 at about 3 dB vs about 5 dB for DeepSIC (128x16) | The gain over nML shows that a learned preconditioner plus a learned "competitive" model can beat the plain relaxed-ML gradient on a non-convex quantised objective |
| [38] | Dreifuerst & Heath, TSP 2022 (SignalNet) | NN for 1-3-bit sinusoids with reconstruction inside the network | Beats periodogram/AIC/MDL/EM-VAMP in MSE. Its "worst-case learning threshold" is **often not exceeded for 1-bit data**: the net mostly learns the output distribution (the prior), not features of the data. | No ML baseline |


**Lessons (INFERENCE):** for 1-2-bit data, (i) the classical bar is GNOMP / multi-start quantiser-likelihood ML; (ii) unfolded one-bit algorithms match their parents ([35]), and LoRD-Net's win over nML is the only verified case of an unfolded quantised-likelihood method beating its non-learned counterpart; (iii) SignalNet [38] shows that at 1 bit a network can fall back on the prior. The project's ADC-fine-tuned CNN (0.419 at 1-bit/15 dB, vs 0.540 for multi-start ML) should be checked for the same behaviour.

## 6. When does learned beat converged ML? (synthesis, INFERENCE)

| Mechanism | Available on the official ideal bank? | Available under ADC / impairments? | Literature |
|---|---|---|---|
| Better step / search (learned Newton) | **No.** NOMP is converged; search headroom is +0.0051 | Small (multi-start ML already has 13 starts) | [14]-[16], [30], [35]: parity |
| Prior / Bayesian objective (MAP, MMSE, posterior mass) | **Yes, but only by using the benchmark prior** (separation pi/6, CN(0,1/L) gains, L=3) | Yes | [8], [10]-[13], [18], [20] |
| Misspecification correction | No (model is exact) | **Yes** | [22], [23], [36] |
| Decision rule matched to the metric (hit-or-miss gives marginal-posterior mass) | Yes (needs a posterior, so it includes the prior) | Yes | [37] |
| Same accuracy, less compute | Yes (latency) | **Yes**: 482 ms multi-start ML vs about 100 ms hybrid | [14], [21], [18], [33] |

---

## 7. Design recommendations for the IABR-Net decoder (unfolded from NOMP, Mamandipoor et al. 2016)

Each recommendation below gives what to build, the mechanism by which it could beat NOMP, the supporting literature, and a falsification test. The order is cheapest and most informative first.

### R0 (diagnostic, do first, CPU-light): compute the Bayes ceiling before building anything
- **What:** on a few hundred official-bank scenes per SNR, approximate the posterior p(u,v | Ht) under the generator's prior. The gains are CN(0, 1/L) and linear in the data, so they can be **integrated out in closed form**. The marginal likelihood is CN(vec Ht; 0, A A^H / L + sigma^2 I), multiplied by the separation prior. Sample it by importance sampling or MCMC seeded from NOMP, the CNN heat peaks and the truth. Report two numbers:
  - (a) the Pd of the per-component **marginal-posterior-mass-in-+-1-deg** estimator, i.e. the Bayes rule for the Pd metric [37];
  - (b) the Pd of the posterior mode.
- **Why:** the oracle-seeded 0.8261 is *not* an achievable target (at -10 dB, 0 of 55 all-correct oracle solutions fit better). (a) is the true ceiling of any decoder that uses this prior. If (a) is about 0.76, no design below can beat NOMP on the official bank and the paper should say so.
- **Literature:** [1]-[3], [5], [10], [11], [37].

### R1: multi-hypothesis decoder with a learned posterior score (the main bet for ideal hardware)
- **What:** generate K candidates per scene:
  - NOMP;
  - NOMP os8 rc6;
  - the CNN-seeded heat decoder;
  - MMP-style branches on the 2nd-3rd strongest residual peaks at the first detection [24];
  - the min-residual solution;
  - optionally posterior samples from R2.

  Score each candidate with a small network. Its inputs are:
  - the residual energy (deterministic log-likelihood);
  - the **gain-marginalised log-evidence** (R0);
  - per-path local curvature (a Laplace / posterior-mass-in-window term);
  - pairwise separations;
  - |gains|;
  - the CNN heat at the candidate angles;
  - sigma_hat.

  Train with listwise cross-entropy towards the candidate with the most hits (as ChainNet trains towards MAP [8]). Alternatively, select per path: the Bayes rule for Pd is component-wise.
- **Mechanism vs NOMP:** NOMP outputs the residual minimiser. This decoder approximates the Pd-optimal Bayes decision. Its score can prefer a candidate that fits slightly worse but has much more prior and posterior mass. That is exactly the low-SNR situation in verify/REPORT.md.
- **Honesty:** any gain over the residual rule comes from the benchmark prior (separation pi/6, the gain law, L=3) [10]. Report it as such. Evaluate on the sep_* banks and the L != 3 banks, with and without the prior features. Include "oracle selection among the K candidates" as the ceiling of this design, and "residual selection" (= +0.0051) as the classical control.

### R2: refinement on a learned-prior objective (MAP / plug-and-play) instead of learned Newton steps
- **What:** keep Newton (NOMP's step is already optimal for the likelihood), but change the objective to log p(Ht | u, v, x) + lambda(sigma_hat) * log p_phi(u, v, |x|). Options for the prior term:
  - (i) the closed-form gain prior (ridge-regularised LS gains plus the log-det Occam term from R0); this needs no learning;
  - (ii) a small learned configuration prior or score: a separation and ordering potential, or the CNN heat used as a log-prior, in the spirit of plug-and-play [19], LDAMP [18] and DPIR [20].

  Anneal the noise level used in the objective from large to nominal (DPIR schedule [20], annealed Langevin [13]). This smooths the likelihood and reduces outlier lock-in. Run a few stochastic chains and pass them to R1 as candidates.
- **Mechanism:** the fixed point moves from ML to MAP or posterior mass. This is the only route in the literature that beats a matched classical estimator at low SNR on correctly specified data.
- **Risk:** LVAMP = VAMP [15]. With an uninformative prior, nothing is gained. Off-prior, a learned prior hurts ([10], [13]), so gate lambda on a validation check and report the sep_*/L != 3 results.

### R3: condition the unfolded decoder on SNR, bits and impairment level (hypernetwork)
- **What:** estimate sigma_hat from the residual (as in LDAMP [18]) and append the ADC bit count / impairment flags. A hypernetwork [29] or per-layer adaptive rule [17] outputs:
  - step damping;
  - lambda for R2;
  - the number of candidates K and the stop threshold (mpNet-style SC2 [22]);
  - the self-calibration strength (exp5 StagedSC already has a learnable strength; make it conditional);
  - for ADC data, **the noise variance assumed inside the quantiser likelihood**.
- **Mechanism vs NOMP and ML:** classical NOMP and quantised ML use fixed thresholds and an assumed SNR. ML loses 0.04-0.07 Pd when its SNR assumption is off by 5 dB (adversarial s3). A learned sigma estimate and per-scene hyperparameters address this directly.
- **Evidence it helps:** robustness on unseen distributions [17]; near per-channel-trained performance without retraining [29].
- **Test:** mismatched-SNR ADC banks and the impairment-severity sweeps, against ML with the true SNR and with a +-5 dB SNR error.

### R4: unfolded GNOMP with learned preconditioning and annealing for 1-2-bit ADCs
- **What:** start from the ADC-fine-tuned CNN seeds. Unfold the GNOMP / quantiser-likelihood Newton iterations [33], with:
  - a learned per-layer positive-definite (or diagonal) preconditioner (LoRD-Net [36]);
  - a learned per-layer "temperature" (effective noise variance) that decreases to the nominal value, which smooths the probit likelihood (graduated non-convexity, [20]);
  - R1 selection over a few annealed runs instead of 13 random starts.
- **Mechanism vs the strongest classical method** (multi-start quantised ML: 0.540 / 0.682 / 0.275 / 0.476 at 482 ms): equal or better accuracy from fewer, better-placed starts plus smoothing, at less than 100 ms. The selector targets the remaining objective headroom: ML from the true angles reaches 0.626 / 0.719 / 0.439 / 0.540. The hybrid (ML from network seeds) already shows +0.032* at 1-bit/15 dB, so the seeds carry information the 13 starts lack.
- **Baselines to keep named:** GNOMP [33], multi-start quantised ML, the hybrid, and the CNN read-out alone.

### R5: train for the metric, with bias and prior-shift control
- **What:** replace MSE or Newton-imitation losses with a smoothed hit-rate loss, e.g. mean of sigmoid((1 deg - |err|) / tau) under Hungarian matching. Add the bias-constrained term of [10], or train on a mixture of separations and L values, so the learned score is not tied to sep = pi/6 and L = 3.
- **Mechanism:** the Pd metric is a hit-or-miss cost, so its Bayes rule is mode-seeking (posterior mass in the window) [37]. MSE training pulls towards the posterior mean, which can lie between two hypotheses and miss both. Bias control keeps the decoder honest on off-prior banks.

### R6 (latency, not accuracy, on the official bank): variable depth and learned stopping
- **What:** stop the cyclic rounds per scene when the residual meets a noise-scaled threshold (mpNet SC2 [22]), or with a learned stop policy [28]. Skip R1/R2 when sigma_hat is high (at 15-25 dB NOMP is already within 0.004-0.008 of the oracle). For L-unknown banks, add a learned order selector ([7], [26]) against NOMP-CFAR [25].
- **Mechanism:** the decoder runs at about 98 ms per scene, against a NOMP that is fast at high SNR. Spending compute only on low-SNR scenes can make the decoder match NOMP's accuracy at lower average latency.
- **Not an accuracy claim on the official bank,** because L is given there.

**Expected outcome (INFERENCE):**
- On the ideal official bank, any significant gain over NOMP will come from R1/R2 using the benchmark prior. It should be largest at -10 to 0 dB and should shrink or vanish on prior-violating banks.
- Under 1-2-bit ADCs and impairments, R3 + R4 compete with the strongest classical methods without exploiting the prior, through misspecification handling and SNR adaptation.
- If R0's Bayes ceiling is close to NOMP, report that as a null result.

---

## 8. Not found / caveats
- I found **no paper that unfolds NOMP itself** into a learned network. NeuPLSE [21] is the closest; it does not cite or run NOMP. Searches on "deep unfolded NOMP" returned only NOMP variants (NOMP-CFAR [25], GNOMP [33]).
- I found **no verified paper in which a neural estimator beats a converged ML estimator in the threshold region on prior-free, correctly specified data.** [6] reports parity. [7] and [8] compare against genie (truth-started) local ML. [4] beats an ML whose search was shown not to be global.
- Not verified (search hits only, not opened, not cited): Andrieu & Doucet 1999 (RJ-MCMC sinusoids); Johnston & Djuric 1994 (MMSE frequency estimation by importance sampling; repository record opened, but the abstract has no ML comparison, so it is not cited); a 2026 ICASSP "denoising diffusion model for DOA" (citation only).
- [35] numbers come from the arXiv HTML text only; its figures are not readable here. [9] and [28]: abstract-level only, no numbers.

## 9. References (all opened 2026-10-16)

| # | Title | Authors | Venue, year | DOI / URL | Verified | Read |
|---|---|---|---|---|---|---|
| 1 | Threshold region performance of maximum likelihood direction of arrival estimators | F. Athley | IEEE TSP 53(4):1359-1373, 2005 | 10.1109/TSP.2005.843717 | yes | Crossref + OpenAlex abstract |
| 2 | Threshold region performance of deterministic maximum likelihood DOA estimation of multiple sources | F. Athley | Asilomar 2002, vol. 2, pp. 1283-1287 | 10.1109/ACSSC.2002.1196987 | yes | Crossref + Chalmers record |
| 3 | Mean-squared error and threshold SNR prediction of maximum-likelihood signal parameter estimation with estimated colored noise covariances | C. D. Richmond | IEEE TIT 52(5):2146-2164, 2006 | 10.1109/TIT.2006.872975 | yes | Crossref + OpenAlex abstract |
| 4 | A Method with Lower-than-ML Threshold for Frequency Estimation of Multiple Sinusoids | P. Vishnu, C. S. Ramalingam | arXiv 2008.12608, 2020 (no venue listed) | arxiv.org/abs/2008.12608 | yes (preprint) | ar5iv full text |
| 5 | Ziv-Zakai Bound for DOAs Estimation | Z. Zhang, Z. Shi, Y. Gu | IEEE TSP 71:136-149, 2023 | 10.1109/TSP.2022.3229946 | yes | Crossref + arXiv abstract |
| 6 | Performance Advantages of Deep Neural Networks for Angle of Arrival Estimation | O. Bialer, N. Garnett, T. Tirer | ICASSP 2019 (per arXiv) | arXiv 1902.03569 | yes (journal DOI not checked) | ar5iv full text |
| 7 | A Machine Learning Approach to DoA Estimation and Model Order Selection for Antenna Arrays With Subarray Sampling | A. Barthelme, W. Utschick | IEEE TSP 69:3075-3087, 2021 | 10.1109/TSP.2021.3081047; arXiv 2009.12858 | yes | ar5iv full text |
| 8 | ChainNet: Neural Network-Based Successive Spectral Analysis | A. Barthelme, W. Utschick | arXiv 2105.03742, 2021/22 (no venue listed) | arxiv.org/abs/2105.03742 | yes (preprint) | ar5iv full text |
| 9 | Deep-MLE: Fusion between a Neural Network and MLE for a Single Snapshot DOA Estimation | M. L. Lima de Oliveira, M. J. G. Bekooij | ICASSP 2022, pp. 3673-3677 | 10.1109/ICASSP43922.2022.9747692 | yes | repository abstract |
| 10 | Learning to Estimate Without Bias | T. Diskin, Y. C. Eldar, A. Wiesel | IEEE TSP 71:2162-2171, 2023 (per DBLP listing) | arXiv 2110.12403 | yes (journal pages via DBLP snippet; DOI not checked) | ar5iv full text |
| 11 | Variational Bayesian Inference of Line Spectra (VALSE) | M.-A. Badiu, T. L. Hansen, B. H. Fleury | IEEE TSP, 2017 (DOI per arXiv record) | 10.1109/TSP.2017.2655489; arXiv 1604.03744 | yes | arXiv abstract + ar5iv full text (first 100k chars) |
| 12 | An Asymptotically MSE-Optimal Estimator Based on Gaussian Mixture Models | M. Koller, B. Fesl, N. Turan, W. Utschick | IEEE TSP 70, 2022 (DOI per arXiv record; pages 4109-4123 per author list, not opened) | 10.1109/TSP.2022.3194348; arXiv 2112.12499 | yes | arXiv abstract |
| 13 | MIMO Channel Estimation Using Score-Based Generative Models | M. Arvinte, J. I. Tamir | IEEE TWC 22(6):3698-3713, 2023 | 10.1109/TWC.2022.3220784 | yes | Crossref + ar5iv full text |
| 14 | Learning Fast Approximations of Sparse Coding (LISTA) | K. Gregor, Y. LeCun | ICML 2010, pp. 399-406 | mlanthology.org/icml/2010/gregor2010icml-learning | yes | proceedings abstract |
| 15 | AMP-Inspired Deep Networks for Sparse Linear Inverse Problems | M. Borgerding, P. Schniter, S. Rangan | IEEE TSP 65(16):4293-4308, 2017 | 10.1109/TSP.2017.2708040; arXiv 1612.01183 | yes | arXiv abstract |
| 16 | ALISTA: Analytic Weights Are as Good as Learned Weights in LISTA | J. Liu, X. Chen, Z. Wang, W. Yin | ICLR 2019 | mlanthology.org/iclr/2019/liu2019iclr-alista | yes | proceedings abstract |
| 17 | Hyperparameter Tuning is All You Need for LISTA | X. Chen, J. Liu, Z. Wang, W. Yin | NeurIPS 2021 | arXiv 2110.15900 | yes | arXiv abstract |
| 18 | Learned D-AMP: Principled Neural Network Based Compressive Image Recovery | C. A. Metzler, A. Mousavi, R. G. Baraniuk | NeurIPS 2017 (NIPS 30) | arXiv 1704.06625; proceedings.neurips.cc (2017 hash 8597a6cf...) | yes | ar5iv full text |
| 19 | Plug-and-Play Priors for Model Based Reconstruction | S. V. Venkatakrishnan, C. A. Bouman, B. Wohlberg | IEEE GlobalSIP 2013, pp. 945-948 | 10.1109/GlobalSIP.2013.6737048 | yes | Crossref + ORNL abstract |
| 20 | Plug-and-Play Image Restoration With Deep Denoiser Prior (DPIR) | K. Zhang, Y. Li, W. Zuo, L. Zhang, L. Van Gool, R. Timofte | IEEE TPAMI 44(10):6360-6376, 2022 | 10.1109/TPAMI.2021.3088914; arXiv 2008.13751 | yes | Crossref + ar5iv full text |
| 21 | Low-Complexity Neural Pursuit for Line Spectral Estimation (NeuPLSE) | C. Liu, W. Jiang, X. Yuan | IEEE TSP 74:3317-3332, 2026 | 10.1109/TSP.2026.3715966 (as printed in arXiv 2609.22731) | yes (DOI from the paper's own text, not Crossref) | arXiv HTML full text |
| 22 | mpNet: Variable Depth Unfolded Neural Network for Massive MIMO Channel Estimation | T. Yassine, L. Le Magoarou | IEEE TWC 21(7):5703-5714, 2022 | 10.1109/TWC.2022.3142737 | yes | Crossref + arXiv HTML full text |
| 23 | SubspaceNet: Deep Learning-Aided Subspace Methods for DoA Estimation | D. H. Shmuel, J. P. Merkofer, G. Revach, R. J. G. van Sloun, N. Shlezinger | IEEE TVT 74(3):4962-4976, 2025 | 10.1109/TVT.2024.3496119 | yes | OpenAlex abstract |
| 24 | Multipath Matching Pursuit | S. Kwon, J. Wang, B. Shim | IEEE TIT 60(5):2986-3001, 2014 | 10.1109/TIT.2014.2310482; arXiv 1308.4791 | yes (DOI from the search listing; full text read) | ar5iv full text |
| 25 | CFAR based NOMP for Line Spectral Estimation and Detection | M. Xu, J. Zhu, J. Fang, N. Zhang, Z. Xu | arXiv 2210.10302, 2022 | arxiv.org/abs/2210.10302 | yes (preprint) | arXiv abstract |
| 26 | Model-Aided Deep Neural Network for Source Number Detection | Y. Yang, F. Gao, C. Qian, G. Liao | IEEE SPL 27:91-95, 2020 | 10.1109/LSP.2019.2957673 | yes | OpenAlex abstract |
| 27 | Data-driven Estimation of Sinusoid Frequencies (DeepFreq) | G. Izacard, S. Mohan, C. Fernandez-Granda | NeurIPS 32, 2019 | arXiv 1906.00823 | yes | ar5iv full text |
| 28 | Learning To Stop While Learning To Predict | X. Chen, H. Dai, Y. Li, X. Gao, L. Song | ICML 2020, PMLR 119:1520-1530 | proceedings.mlr.press/v119/chen20c.html | yes | PMLR abstract |
| 29 | Deep HyperNetwork-Based MIMO Detection | M. Goutay, F. Ait Aoudia, J. Hoydis | IEEE SPAWC 2020, pp. 1-5 | 10.1109/SPAWC48557.2020.9154283; arXiv 2002.02750 | yes | Crossref + ar5iv full text |
| 30 | Learning to Detect (DetNet) | N. Samuel, T. Diskin, A. Wiesel | IEEE TSP 67(10):2554-2564, 2019 | arXiv 1805.07631 (journal DOI not checked) | yes | ar5iv full text |
| 31 | Generalized Approximate Message Passing for Estimation with Random Linear Mixing | S. Rangan | IEEE ISIT 2011, pp. 2168-2172 | 10.1109/ISIT.2011.6033942; arXiv 1010.5141 | yes | Crossref + arXiv abstract |
| 32 | Channel Estimation in Broadband Millimeter Wave MIMO Systems With Few-Bit ADCs | J. Mo, P. Schniter, R. W. Heath | IEEE TSP 66(5):1141-1154, 2018 | 10.1109/TSP.2017.2781644 | yes | Crossref + ar5iv full text |
| 33 | Line Spectrum Estimation and Detection With Few-Bit ADCs: Theoretical Analysis and Generalized NOMP Algorithm (GNOMP) | J. Zhu, H. Zhang, N. Zhang, J. Fang, F. Qu | IEEE TAES 62:3933-3951, 2026 | 10.1109/TAES.2025.3649136; arXiv 2307.00491 | yes | Crossref + arXiv HTML full text |
| 34 | Gridless Variational Bayesian Inference of Line Spectral from Quantized Samples (VALSE-EP) | J. Zhu, Q. Zhang, X. Meng | China Communications 18(10):77-95, 2021 | 10.23919/JCC.2021.10.005; arXiv 1811.05680 | yes | Crossref + arXiv abstract |
| 35 | Model-Based Learning for DOA Estimation with One-Bit Single-Snapshot Sparse Arrays | Y. Hu, S. Sun, Y. D. Zhang | IEEE JSTSP (accepted per arXiv), 2025 | arXiv 2502.17473 | partial (journal DOI not found) | arXiv HTML full text |
| 36 | LoRD-Net: Unfolded Deep Detection Network With Low-Resolution Receivers | S. Khobahi, N. Shlezinger, M. Soltanalian, Y. C. Eldar | IEEE TSP 69:5651-5664, 2021 | 10.1109/TSP.2021.3117503; arXiv 2102.02993 | yes | Crossref + ar5iv full text |
| 37 | EECE 522 lecture notes, Ch. 11B (MAP; hit-or-miss cost gives MAP; a per-component cost gives maximisation of the 1-D marginal posterior), following S. M. Kay, Fundamentals of Statistical Signal Processing: Estimation Theory, Prentice Hall 1993, Ch. 11 | M. Fowler (Binghamton) | lecture notes | ws2.binghamton.edu/fowler/.../EECE 522 Notes_26 Ch_11B.pdf | yes (notes read; the Kay book itself not opened) | PDF text extracted |
| 38 | SignalNet: A Low Resolution Sinusoid Decomposition and Estimation Network | R. Dreifuerst, R. W. Heath Jr. | IEEE TSP 70:4454-4467, 2022 | 10.1109/TSP.2022.3201336; arXiv 2106.05490 | yes | arXiv abstract |
| 39 | Newtonized Orthogonal Matching Pursuit: Frequency Estimation Over the Continuum | B. Mamandipoor, D. Ramasamy, U. Madhow | IEEE TSP 64(19):5066-5081, 2016 | 10.1109/TSP.2016.2580523; arXiv 1509.01942 | yes | arXiv abstract |
| 40 | Wireless Propagation Parameter Estimation with Convolutional Neural Networks | S. Schieler, S. Semper, R. Thomä | Int. J. Microw. Wirel. Technol. 17:892-899, 2025 | 10.1017/S1759078725000431; arXiv 2506.23621 | yes | arXiv abstract (details in ../../lit/baselines_survey.md R22) |
| 41 | Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing | V. Monga, Y. Li, Y. C. Eldar | IEEE SPM 38(2):18-44, 2021 | 10.1109/MSP.2020.3016905; arXiv 1912.10557 | yes | arXiv abstract |

Earlier verified surveys in `../../lit/when_dl_helps.md` and `../../lit/baselines_survey.md` cover more of the DL-vs-classical DOA literature. Of those papers, YOLO+Newton vs NOMP (Han et al., JSAC 2020) and CKNet+NOMP (Li et al., TWC 2025) are the only ones that run NOMP. Both keep Newton/NOMP refinement inside their own pipelines.
