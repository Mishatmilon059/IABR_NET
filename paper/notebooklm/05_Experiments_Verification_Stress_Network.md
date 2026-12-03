# Verification, stress tests, IABC, all-neural pipeline, severe-impairment fine-tuning

Independent NOMP verification, stress tests under hardware impairments, IABC-v2 adversarial verdict, all-neural pipeline vs published networks, severe-impairment fine-tuning, unfolded decoder v2 diagnosis.


---

## SOURCE FILE: verify/REPORT.md
(original path: paper/evidence/deep_research/verify/REPORT.md)

# Independent verification of the NOMP-only (no network) result

Folder: `paper/evidence/deep_research/verify/`. Every number below is printed by a script in this folder; its stdout is in the `.log` next to it. Large arrays are in `cache/` (gitignored). No existing file was modified.

## Verdict

* An independently written NOMP (`nomp_mine.py`, separable-correlation Newton, written from the algorithm description; the notebook decoder was read only for the sign/angle conventions) reproduces the cached `NOMP_no_network` predictions on all 10 banks, scene by scene: official 1.0000, T2_d5 1.0000, gain_g4_snr15 1.0000, oodphase_d15_snr15 1.0000, L8_snr0 1.0000, L8_snr15 1.0000, sep_5deg_snr15 1.0000, sep_2deg_snr15 1.0000, phase_d0_snr0 1.0000, phase_d0_snr15 1.0000 of scenes agree to < 1e-6 rad (max difference over all banks 5.6e-14 rad).
* An independently written metric (`metric_mine.py`) agrees with `common.scene_stats/metric_by_snr` and with the notebook `metrics()` on all 10 cached prediction sets of the official bank: per-scene counts identical, worst |difference| of a mean metric 1.1e-16; paired bootstrap identical to `common.boot_metrics` (max |diff| 2.2e-16). No mismatch.
* Input check: cached `Ht` = `to_ant(Y)` recomputed from the frozen bank, 200 scenes, max relative error 1.5e-07 (complex64 storage).
* **The NOMP-only claim is confirmed**: official bank paper-style Pd NOMP 0.7581 [0.7544, 0.7618] vs U-Net 0.7366 (strict 0.6940), IABR-v2 dual 0.7551, IABR-Net heat-seeded 0.7503, network only 0.4507. Neither network-based decoder beats NOMP on the official bank (both paired differences are negative with CIs excluding 0). Of the 10 banks, the networked decoders are clearly ahead of NOMP only on gain_g4_snr15.
* Headroom (official): seeding the same Newton+cyclic decoder at the true (u,v) gives Pd 0.8261 (+0.0680), but almost all of that gap is at low SNR and comes from scenes where the true-seeded local optimum fits the data WORSE than NOMP's solution. Keeping the oracle start only where the objective prefers it (lower residual) gives 0.7632 (+0.0051 [+0.0041, +0.0061]): NOMP's search loses about half a point of Pd against what its objective can certify.

## Method notes

* **Channel**: Y (16x16 beamspace) -> Hant = W_IDEAL Y F_IDEAL^H; atom a(u,v)[n,m] = exp(-j n u + j m v), u = pi cos(psi) (AoA), v = pi cos(phi) (AoD); psi = arccos(wrap(u)/pi), phi = arccos(wrap(v)/pi). Input = `Ht` of `outputs/cache/net__<bank>.npz` (complex64, cast to complex128).
* **NOMP (mine)**, known L, per step: 64x64 zero-padded FFT of the residual (bin (k1,k2) <-> u = -2 pi k1/64, v = 2 pi k2/64), argmax seed; 4 single-path Newton steps on |<a,r>|^2 (step only where the Hessian is negative definite; each component clipped to 2 pi/64); cyclic re-estimation of all detected paths, 3 rounds, 2 Newton steps per path against y minus the LS fit of the others (LS gains recomputed before every path, ridge 1e-9); LS gains; residual update. Correlation derivatives use the separable form p(u)^T R q(v) (different arithmetic from the notebook's 256-term sums). Deterministic.
* **Oracle-seeded**: same cyclic re-estimation started at the true (u,v) of all L paths (3 rounds; 10 rounds as sensitivity), known L.
* **Metric (mine)**: scenes with fewer than L predictions are dropped (paper-style) or count 2L misses (strict); otherwise the first L predictions are matched to the truth by the minimum total Euclidean distance in raw (psi,phi) (exhaustive over L! permutations), component errors wrapped to (-180,180] deg, good if |e| <= 1 deg; RMSE over good components; per SNR group, then mean over groups. CIs: paired bootstrap, 2000 resamples within SNR groups, seed 0, percentile 95%; the same resample indices for all methods of a bank.
* **Method sources**: U-Net = `pred__U-Net_paper` cache; IABR-v2 dual = `pred__IABR-v2`; network only = `pred__v2_network_only_no_physics`; NOMP (cached) = `pred__NOMP_no_network`; NOMP+selfcal = `new_results/preds/selfcal_pred__<bank>`; IABR-Net heat = `new_results/preds_heat/<bank>`. For sep_2deg_snr15, phase_d0_snr0 and phase_d0_snr15 there was no network-only cache and no heat-seeded prediction; `fill_missing.py` recomputed them with the notebook `parabolic_heat_decode` and the `heat_main.py` recipe after checking that both recipes reproduce existing caches exactly (`fill_missing.log`: max |diff| 4.4e-16 and 0 rad).
* **Latency**: single thread (OMP/OPENBLAS/MKL = 1 before import, torch.set_num_threads(1)), Windows-11-10.0.26200-SP0, numpy 2.3.5, torch 2.7.1+cu118; official scenes, L=3, 5 warm-ups, median of 60 runs. The CPU forward reproduces the cached heat/Hc up to max |diff| 2.8e-04 / 3.3e-06.

## Per-scene agreement, NOMP (mine) vs cached NOMP_no_network

| bank | N | scenes max diff < 1e-6 rad | scenes max diff < 0.01 deg | max diff (rad) |
|---|---|---|---|---|
| official | 8000 | 1.0000 | 1.0000 | 4.3e-14 |
| T2_d5 | 8000 | 1.0000 | 1.0000 | 5.6e-14 |
| gain_g4_snr15 | 500 | 1.0000 | 1.0000 | 1.7e-14 |
| oodphase_d15_snr15 | 500 | 1.0000 | 1.0000 | 8.4e-15 |
| L8_snr0 | 500 | 1.0000 | 1.0000 | 1.2e-14 |
| L8_snr15 | 500 | 1.0000 | 1.0000 | 2.2e-14 |
| sep_5deg_snr15 | 500 | 1.0000 | 1.0000 | 2.3e-15 |
| sep_2deg_snr15 | 500 | 1.0000 | 1.0000 | 4.2e-15 |
| phase_d0_snr0 | 500 | 1.0000 | 1.0000 | 6.2e-15 |
| phase_d0_snr15 | 500 | 1.0000 | 1.0000 | 1.7e-14 |

## Metric cross-check (official bank, mean over SNR; mine / common.py / notebook metrics())

| prediction set | pd_paper | pd_strict | pd_source | rmse | per-scene counts identical | max abs diff |
|---|---|---|---|---|---|---|
| pred__IABR-v2__official | 0.7551 / 0.7551 / 0.7551 | 0.7551 / 0.7551 | 0.6681 / 0.6681 | 0.3337 / 0.3337 | True | 5.6e-17 |
| pred__NOMP_no_network__official | 0.7581 / 0.7581 / 0.7581 | 0.7581 / 0.7581 | 0.6741 / 0.6741 | 0.3277 / 0.3277 | True | 5.6e-17 |
| pred__U-Net_paper__official | 0.7366 / 0.7366 / 0.7366 | 0.6940 / 0.6940 | 0.6035 / 0.6035 | 0.3611 / 0.3611 | True | 5.6e-17 |
| pred__v2_greedy_init_only__official | 0.7548 / 0.7548 / 0.7548 | 0.7548 / 0.7548 | 0.6680 / 0.6680 | 0.3334 / 0.3334 | True | 5.6e-17 |
| pred__v2_heatmap_init_only__official | 0.7503 / 0.7503 / 0.7503 | 0.7503 / 0.7503 | 0.6642 / 0.6642 | 0.3329 / 0.3329 | True | 1.1e-16 |
| pred__v2_network_only_no_physics__official | 0.4507 / 0.4507 / 0.4507 | 0.4507 / 0.4507 | 0.2401 / 0.2401 | 0.5660 / 0.5660 | True | 1.1e-16 |
| pred__v2_no_IABC__official | 0.7580 / 0.7580 / 0.7580 | 0.7580 / 0.7580 | 0.6721 / 0.6721 | 0.3291 / 0.3291 | True | 5.6e-17 |
| pred__v2_no_self-cal__official | 0.7503 / 0.7503 / 0.7503 | 0.7503 / 0.7503 | 0.6602 / 0.6602 | 0.3424 / 0.3424 | True | 0.0e+00 |
| selfcal_pred__official | 0.7576 / 0.7576 / 0.7576 | 0.7576 / 0.7576 | 0.6720 / 0.6720 | 0.3288 / 0.3288 | True | 1.1e-16 |
| official | 0.7503 / 0.7503 / 0.7503 | 0.7503 / 0.7503 | 0.6642 / 0.6642 | 0.3329 / 0.3329 | True | 1.1e-16 |

## Side-by-side, per bank (mean over SNR groups; 95% paired-bootstrap percentile CI, 2000 resamples within SNR groups, seed 0)

### official  (N=8000, L=[3], SNR groups=[-10, -5, 0, 5, 10, 15, 20, 25])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.7366 [0.7327, 0.7405] | 0.6940 [0.6890, 0.6991] | 0.3611 [0.3577, 0.3644] | 538 |
| IABR-v2 dual | 0.7551 [0.7513, 0.7587] | 0.7551 [0.7513, 0.7587] | 0.3337 [0.3304, 0.3368] | 0 |
| IABR-Net heat | 0.7503 [0.7463, 0.7540] | 0.7503 [0.7463, 0.7540] | 0.3329 [0.3297, 0.3361] | 0 |
| network only | 0.4507 [0.4460, 0.4551] | 0.4507 [0.4460, 0.4551] | 0.5660 [0.5625, 0.5696] | 0 |
| NOMP (cached) | 0.7581 [0.7544, 0.7618] | 0.7581 [0.7544, 0.7618] | 0.3277 [0.3243, 0.3307] | 0 |
| NOMP (mine) | 0.7581 [0.7544, 0.7618] | 0.7581 [0.7544, 0.7618] | 0.3277 [0.3243, 0.3307] | 0 |
| NOMP+selfcal | 0.7576 [0.7540, 0.7611] | 0.7576 [0.7540, 0.7611] | 0.3288 [0.3256, 0.3319] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.0078 [-0.0095, -0.0061] | -0.0078 [-0.0095, -0.0061] | +0.0053 [+0.0032, +0.0075] |
| IABR-v2 dual - NOMP | -0.0030 [-0.0043, -0.0016] | -0.0030 [-0.0043, -0.0016] | +0.0060 [+0.0041, +0.0079] |
| NOMP - U-Net | +0.0215 [+0.0181, +0.0248] | +0.0641 [+0.0602, +0.0680] | -0.0334 [-0.0373, -0.0297] |
| network only - NOMP | -0.3074 [-0.3117, -0.3032] | -0.3074 [-0.3117, -0.3032] | +0.2384 [+0.2339, +0.2430] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |

### T2_d5  (N=8000, L=[3], SNR groups=[-10, -5, 0, 5, 10, 15, 20, 25])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.7277 [0.7238, 0.7318] | 0.6946 [0.6897, 0.6995] | 0.3713 [0.3679, 0.3746] | 427 |
| IABR-v2 dual | 0.7452 [0.7414, 0.7489] | 0.7452 [0.7414, 0.7489] | 0.3442 [0.3407, 0.3473] | 0 |
| IABR-Net heat | 0.7412 [0.7372, 0.7452] | 0.7412 [0.7372, 0.7452] | 0.3433 [0.3399, 0.3465] | 0 |
| network only | 0.4478 [0.4430, 0.4526] | 0.4478 [0.4430, 0.4526] | 0.5660 [0.5626, 0.5696] | 0 |
| NOMP (cached) | 0.7468 [0.7429, 0.7506] | 0.7468 [0.7429, 0.7506] | 0.3415 [0.3383, 0.3446] | 0 |
| NOMP (mine) | 0.7468 [0.7429, 0.7506] | 0.7468 [0.7429, 0.7506] | 0.3415 [0.3383, 0.3446] | 0 |
| NOMP+selfcal | 0.7476 [0.7438, 0.7513] | 0.7476 [0.7438, 0.7513] | 0.3412 [0.3379, 0.3442] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.0056 [-0.0073, -0.0038] | -0.0056 [-0.0073, -0.0038] | +0.0018 [-0.0002, +0.0038] |
| IABR-v2 dual - NOMP | -0.0017 [-0.0031, -0.0003] | -0.0017 [-0.0031, -0.0003] | +0.0027 [+0.0007, +0.0045] |
| NOMP - U-Net | +0.0191 [+0.0158, +0.0223] | +0.0522 [+0.0484, +0.0559] | -0.0299 [-0.0338, -0.0264] |
| network only - NOMP | -0.2990 [-0.3035, -0.2946] | -0.2990 [-0.3035, -0.2946] | +0.2245 [+0.2201, +0.2292] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |

### gain_g4_snr15  (N=500, L=[3], SNR groups=[15])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.8126 [0.7938, 0.8293] | 0.8093 [0.7900, 0.8263] | 0.3143 [0.3023, 0.3252] | 2 |
| IABR-v2 dual | 0.9123 [0.8990, 0.9247] | 0.9123 [0.8990, 0.9247] | 0.2473 [0.2344, 0.2593] | 0 |
| IABR-Net heat | 0.9110 [0.8967, 0.9237] | 0.9110 [0.8967, 0.9237] | 0.2495 [0.2374, 0.2618] | 0 |
| network only | 0.4780 [0.4583, 0.4973] | 0.4780 [0.4583, 0.4973] | 0.5742 [0.5602, 0.5876] | 0 |
| NOMP (cached) | 0.8697 [0.8547, 0.8840] | 0.8697 [0.8547, 0.8840] | 0.2727 [0.2616, 0.2835] | 0 |
| NOMP (mine) | 0.8697 [0.8547, 0.8840] | 0.8697 [0.8547, 0.8840] | 0.2727 [0.2616, 0.2835] | 0 |
| NOMP+selfcal | 0.8950 [0.8800, 0.9080] | 0.8950 [0.8800, 0.9080] | 0.2408 [0.2293, 0.2519] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | +0.0413 [+0.0307, +0.0520] | +0.0413 [+0.0307, +0.0520] | -0.0232 [-0.0366, -0.0095] |
| IABR-v2 dual - NOMP | +0.0427 [+0.0327, +0.0530] | +0.0427 [+0.0327, +0.0530] | -0.0254 [-0.0389, -0.0115] |
| NOMP - U-Net | +0.0571 [+0.0430, +0.0718] | +0.0603 [+0.0457, +0.0757] | -0.0416 [-0.0537, -0.0293] |
| network only - NOMP | -0.3917 [-0.4140, -0.3693] | -0.3917 [-0.4140, -0.3693] | +0.3015 [+0.2827, +0.3200] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |

### oodphase_d15_snr15  (N=500, L=[3], SNR groups=[15])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.8454 [0.8300, 0.8593] | 0.8437 [0.8280, 0.8580] | 0.3414 [0.3301, 0.3526] | 1 |
| IABR-v2 dual | 0.8693 [0.8547, 0.8833] | 0.8693 [0.8547, 0.8833] | 0.3104 [0.2996, 0.3217] | 0 |
| IABR-Net heat | 0.8667 [0.8510, 0.8813] | 0.8667 [0.8510, 0.8813] | 0.3107 [0.2998, 0.3216] | 0 |
| network only | 0.4917 [0.4723, 0.5100] | 0.4917 [0.4723, 0.5100] | 0.5901 [0.5766, 0.6032] | 0 |
| NOMP (cached) | 0.8633 [0.8487, 0.8777] | 0.8633 [0.8487, 0.8777] | 0.3199 [0.3081, 0.3316] | 0 |
| NOMP (mine) | 0.8633 [0.8487, 0.8777] | 0.8633 [0.8487, 0.8777] | 0.3199 [0.3081, 0.3316] | 0 |
| NOMP+selfcal | 0.8730 [0.8583, 0.8873] | 0.8730 [0.8583, 0.8873] | 0.3126 [0.3019, 0.3240] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | +0.0033 [-0.0057, +0.0123] | +0.0033 [-0.0057, +0.0123] | -0.0092 [-0.0194, +0.0008] |
| IABR-v2 dual - NOMP | +0.0060 [-0.0017, +0.0140] | +0.0060 [-0.0017, +0.0140] | -0.0095 [-0.0196, +0.0004] |
| NOMP - U-Net | +0.0180 [+0.0070, +0.0284] | +0.0197 [+0.0083, +0.0297] | -0.0216 [-0.0333, -0.0095] |
| network only - NOMP | -0.3717 [-0.3917, -0.3510] | -0.3717 [-0.3917, -0.3510] | +0.2702 [+0.2523, +0.2873] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |

### L8_snr0  (N=500, L=[8], SNR groups=[0])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.4746 [0.4593, 0.4901] | 0.2924 [0.2691, 0.3144] | 0.4974 [0.4867, 0.5087] | 192 |
| IABR-v2 dual | 0.5028 [0.4898, 0.5158] | 0.5028 [0.4898, 0.5158] | 0.4748 [0.4665, 0.4833] | 0 |
| IABR-Net heat | 0.4983 [0.4851, 0.5110] | 0.4983 [0.4851, 0.5110] | 0.4794 [0.4714, 0.4883] | 0 |
| network only | 0.4422 [0.4296, 0.4545] | 0.4422 [0.4296, 0.4545] | 0.5257 [0.5164, 0.5342] | 0 |
| NOMP (cached) | 0.5019 [0.4880, 0.5146] | 0.5019 [0.4880, 0.5146] | 0.4741 [0.4659, 0.4823] | 0 |
| NOMP (mine) | 0.5019 [0.4880, 0.5146] | 0.5019 [0.4880, 0.5146] | 0.4741 [0.4659, 0.4823] | 0 |
| NOMP+selfcal | 0.5016 [0.4879, 0.5141] | 0.5016 [0.4879, 0.5141] | 0.4744 [0.4662, 0.4828] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.0036 [-0.0096, +0.0022] | -0.0036 [-0.0096, +0.0022] | +0.0053 [+0.0001, +0.0111] |
| IABR-v2 dual - NOMP | +0.0009 [-0.0023, +0.0041] | +0.0009 [-0.0023, +0.0041] | +0.0007 [-0.0029, +0.0046] |
| NOMP - U-Net | +0.0272 [+0.0133, +0.0413] | +0.2095 [+0.1894, +0.2296] | -0.0233 [-0.0364, -0.0106] |
| network only - NOMP | -0.0596 [-0.0695, -0.0499] | -0.0596 [-0.0695, -0.0499] | +0.0516 [+0.0396, +0.0625] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |

### L8_snr15  (N=500, L=[8], SNR groups=[15])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.8230 [0.8111, 0.8349] | 0.6864 [0.6561, 0.7131] | 0.3226 [0.3141, 0.3306] | 83 |
| IABR-v2 dual | 0.8628 [0.8530, 0.8725] | 0.8628 [0.8530, 0.8725] | 0.2850 [0.2778, 0.2924] | 0 |
| IABR-Net heat | 0.8343 [0.8219, 0.8460] | 0.8343 [0.8219, 0.8460] | 0.2859 [0.2787, 0.2933] | 0 |
| network only | 0.4689 [0.4567, 0.4805] | 0.4689 [0.4567, 0.4805] | 0.5843 [0.5760, 0.5929] | 0 |
| NOMP (cached) | 0.8651 [0.8547, 0.8756] | 0.8651 [0.8547, 0.8756] | 0.2739 [0.2668, 0.2812] | 0 |
| NOMP (mine) | 0.8651 [0.8547, 0.8756] | 0.8651 [0.8547, 0.8756] | 0.2739 [0.2668, 0.2812] | 0 |
| NOMP+selfcal | 0.8648 [0.8552, 0.8745] | 0.8648 [0.8552, 0.8745] | 0.2825 [0.2755, 0.2897] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.0309 [-0.0394, -0.0229] | -0.0309 [-0.0394, -0.0229] | +0.0121 [+0.0054, +0.0186] |
| IABR-v2 dual - NOMP | -0.0024 [-0.0082, +0.0035] | -0.0024 [-0.0082, +0.0035] | +0.0111 [+0.0045, +0.0175] |
| NOMP - U-Net | +0.0421 [+0.0315, +0.0528] | +0.1788 [+0.1550, +0.2074] | -0.0487 [-0.0582, -0.0393] |
| network only - NOMP | -0.3963 [-0.4096, -0.3833] | -0.3963 [-0.4096, -0.3833] | +0.3104 [+0.2993, +0.3213] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |

### sep_5deg_snr15  (N=500, L=[2], SNR groups=[15])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.8693 [0.8458, 0.8924] | 0.5720 [0.5315, 0.6095] | 0.3898 [0.3718, 0.4075] | 171 |
| IABR-v2 dual | 0.8595 [0.8380, 0.8805] | 0.8595 [0.8380, 0.8805] | 0.3798 [0.3631, 0.3949] | 0 |
| IABR-Net heat | 0.5280 [0.4940, 0.5610] | 0.5280 [0.4940, 0.5610] | 0.4206 [0.3988, 0.4417] | 0 |
| network only | 0.4435 [0.4150, 0.4705] | 0.4435 [0.4150, 0.4705] | 0.5490 [0.5321, 0.5662] | 0 |
| NOMP (cached) | 0.8970 [0.8750, 0.9190] | 0.8970 [0.8750, 0.9190] | 0.3427 [0.3221, 0.3619] | 0 |
| NOMP (mine) | 0.8970 [0.8750, 0.9190] | 0.8970 [0.8750, 0.9190] | 0.3427 [0.3221, 0.3619] | 0 |
| NOMP+selfcal | 0.9430 [0.9265, 0.9590] | 0.9430 [0.9265, 0.9590] | 0.2798 [0.2609, 0.2982] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.3690 [-0.4005, -0.3360] | -0.3690 [-0.4005, -0.3360] | +0.0780 [+0.0509, +0.1044] |
| IABR-v2 dual - NOMP | -0.0375 [-0.0555, -0.0195] | -0.0375 [-0.0555, -0.0195] | +0.0371 [+0.0155, +0.0586] |
| NOMP - U-Net | +0.0277 [-0.0031, +0.0577] | +0.3250 [+0.2905, +0.3610] | -0.0471 [-0.0708, -0.0245] |
| network only - NOMP | -0.4535 [-0.4835, -0.4240] | -0.4535 [-0.4835, -0.4240] | +0.2063 [+0.1806, +0.2316] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |

### sep_2deg_snr15  (N=500, L=[2], SNR groups=[15])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.2917 [0.2095, 0.3690] | 0.0245 [0.0150, 0.0345] | 0.6284 [0.5551, 0.7027] | 458 |
| IABR-v2 dual | 0.4550 [0.4355, 0.4725] | 0.4550 [0.4355, 0.4725] | 0.5324 [0.5101, 0.5543] | 0 |
| IABR-Net heat (recomputed (fill_missing.py)) | 0.3415 [0.3220, 0.3620] | 0.3415 [0.3220, 0.3620] | 0.5632 [0.5395, 0.5886] | 0 |
| network only (recomputed (fill_missing.py)) | 0.2885 [0.2720, 0.3045] | 0.2885 [0.2720, 0.3045] | 0.5437 [0.5225, 0.5639] | 0 |
| NOMP (cached) | 0.5880 [0.5625, 0.6120] | 0.5880 [0.5625, 0.6120] | 0.5518 [0.5356, 0.5675] | 0 |
| NOMP (mine) | 0.5880 [0.5625, 0.6120] | 0.5880 [0.5625, 0.6120] | 0.5518 [0.5356, 0.5675] | 0 |
| NOMP+selfcal | 0.7010 [0.6750, 0.7270] | 0.7010 [0.6750, 0.7270] | 0.5077 [0.4918, 0.5227] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.2465 [-0.2740, -0.2180] | -0.2465 [-0.2740, -0.2180] | +0.0114 [-0.0086, +0.0338] |
| IABR-v2 dual - NOMP | -0.1330 [-0.1530, -0.1130] | -0.1330 [-0.1530, -0.1130] | -0.0194 [-0.0391, -0.0017] |
| NOMP - U-Net | +0.2963 [+0.2202, +0.3749] | +0.5635 [+0.5370, +0.5890] | -0.0767 [-0.1531, -0.0032] |
| network only - NOMP | -0.2995 [-0.3270, -0.2730] | -0.2995 [-0.3270, -0.2730] | -0.0081 [-0.0358, +0.0190] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |

### phase_d0_snr0  (N=500, L=[3], SNR groups=[0])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.6784 [0.6576, 0.6982] | 0.5997 [0.5723, 0.6257] | 0.4466 [0.4337, 0.4590] | 58 |
| IABR-v2 dual | 0.6837 [0.6637, 0.7020] | 0.6837 [0.6637, 0.7020] | 0.4237 [0.4114, 0.4355] | 0 |
| IABR-Net heat (recomputed (fill_missing.py)) | 0.6803 [0.6603, 0.6987] | 0.6803 [0.6603, 0.6987] | 0.4239 [0.4116, 0.4358] | 0 |
| network only (recomputed (fill_missing.py)) | 0.5487 [0.5273, 0.5690] | 0.5487 [0.5273, 0.5690] | 0.5420 [0.5299, 0.5541] | 0 |
| NOMP (cached) | 0.6817 [0.6610, 0.6997] | 0.6817 [0.6610, 0.6997] | 0.4243 [0.4124, 0.4367] | 0 |
| NOMP (mine) | 0.6817 [0.6610, 0.6997] | 0.6817 [0.6610, 0.6997] | 0.4243 [0.4124, 0.4367] | 0 |
| NOMP+selfcal | 0.6813 [0.6610, 0.6993] | 0.6813 [0.6610, 0.6993] | 0.4243 [0.4125, 0.4367] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.0013 [-0.0087, +0.0050] | -0.0013 [-0.0087, +0.0050] | -0.0004 [-0.0066, +0.0053] |
| IABR-v2 dual - NOMP | +0.0020 [-0.0030, +0.0067] | +0.0020 [-0.0030, +0.0067] | -0.0006 [-0.0065, +0.0047] |
| NOMP - U-Net | +0.0033 [-0.0135, +0.0201] | +0.0820 [+0.0623, +0.1023] | -0.0223 [-0.0361, -0.0090] |
| network only - NOMP | -0.1330 [-0.1507, -0.1147] | -0.1330 [-0.1507, -0.1147] | +0.1177 [+0.1010, +0.1340] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |

### phase_d0_snr15  (N=500, L=[3], SNR groups=[15])

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped scenes |
|---|---|---|---|---|
| U-Net | 0.9344 [0.9231, 0.9452] | 0.9063 [0.8877, 0.9227] | 0.2542 [0.2435, 0.2652] | 15 |
| IABR-v2 dual | 0.9413 [0.9300, 0.9520] | 0.9413 [0.9300, 0.9520] | 0.2216 [0.2104, 0.2327] | 0 |
| IABR-Net heat (recomputed (fill_missing.py)) | 0.9370 [0.9250, 0.9487] | 0.9370 [0.9250, 0.9487] | 0.2190 [0.2081, 0.2300] | 0 |
| network only (recomputed (fill_missing.py)) | 0.4370 [0.4200, 0.4543] | 0.4370 [0.4200, 0.4543] | 0.5777 [0.5640, 0.5903] | 0 |
| NOMP (cached) | 0.9497 [0.9390, 0.9593] | 0.9497 [0.9390, 0.9593] | 0.2126 [0.2024, 0.2227] | 0 |
| NOMP (mine) | 0.9497 [0.9390, 0.9593] | 0.9497 [0.9390, 0.9593] | 0.2126 [0.2024, 0.2227] | 0 |
| NOMP+selfcal | 0.9470 [0.9363, 0.9573] | 0.9470 [0.9363, 0.9573] | 0.2164 [0.2058, 0.2271] | 0 |

| paired difference | d Pd paper-style [95% CI] | d Pd strict [95% CI] | d RMSE deg [95% CI] |
|---|---|---|---|
| IABR-Net heat - NOMP | -0.0127 [-0.0183, -0.0077] | -0.0127 [-0.0183, -0.0077] | +0.0063 [-0.0014, +0.0148] |
| IABR-v2 dual - NOMP | -0.0083 [-0.0130, -0.0040] | -0.0083 [-0.0130, -0.0040] | +0.0089 [+0.0011, +0.0175] |
| NOMP - U-Net | +0.0153 [+0.0049, +0.0256] | +0.0433 [+0.0313, +0.0573] | -0.0416 [-0.0539, -0.0304] |
| network only - NOMP | -0.5127 [-0.5317, -0.4940] | -0.5127 [-0.5317, -0.4940] | +0.3651 [+0.3474, +0.3819] |
| NOMP (mine) - NOMP (cached) | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |

## Official bank, per SNR (paper-style Pd; strict Pd differs only for U-Net)

| SNR dB | U-Net | IABR-v2 dual | IABR-Net heat | network only | NOMP (cached) | NOMP (mine) | NOMP+selfcal | oracle-seeded (3 rounds) | oracle-seeded (10 rounds) |
|---|---|---|---|---|---|---|---|---|---|
| -10 | 0.2225 | 0.2630 | 0.2602 | 0.2517 | 0.2618 | 0.2618 | 0.2617 | 0.5655 | 0.5647 |
| -5 | 0.4708 | 0.5067 | 0.5042 | 0.4548 | 0.5063 | 0.5063 | 0.5063 | 0.6363 | 0.6333 |
| 0 | 0.6788 | 0.6915 | 0.6855 | 0.5537 | 0.6907 | 0.6907 | 0.6910 | 0.7400 | 0.7375 |
| 5 | 0.8129 | 0.8187 | 0.8142 | 0.5407 | 0.8198 | 0.8198 | 0.8207 | 0.8452 | 0.8418 |
| 10 | 0.8885 | 0.8955 | 0.8878 | 0.5027 | 0.8993 | 0.8993 | 0.9002 | 0.9143 | 0.9125 |
| 15 | 0.9244 | 0.9390 | 0.9355 | 0.4508 | 0.9448 | 0.9448 | 0.9425 | 0.9490 | 0.9487 |
| 20 | 0.9440 | 0.9582 | 0.9512 | 0.4278 | 0.9662 | 0.9662 | 0.9628 | 0.9743 | 0.9732 |
| 25 | 0.9508 | 0.9687 | 0.9640 | 0.4235 | 0.9758 | 0.9758 | 0.9758 | 0.9843 | 0.9842 |
| mean | 0.7366 | 0.7551 | 0.7503 | 0.4507 | 0.7581 | 0.7581 | 0.7576 | 0.8261 | 0.8245 |

U-Net strict Pd per SNR: -10: 0.2027, -5: 0.4143, 0: 0.5967, 5: 0.7478, 10: 0.8325, 15: 0.9032, 20: 0.9280, 25: 0.9270; mean 0.6940

RMSE (deg, detected components) per SNR:

| SNR dB | U-Net | IABR-v2 dual | IABR-Net heat | network only | NOMP (cached) | NOMP (mine) | NOMP+selfcal | oracle-seeded (3 rounds) | oracle-seeded (10 rounds) |
|---|---|---|---|---|---|---|---|---|---|
| -10 | 0.5497 | 0.5355 | 0.5360 | 0.5511 | 0.5350 | 0.5350 | 0.5346 | 0.4293 | 0.4285 |
| -5 | 0.5072 | 0.4953 | 0.4935 | 0.5272 | 0.4966 | 0.4966 | 0.4970 | 0.4692 | 0.4686 |
| 0 | 0.4548 | 0.4328 | 0.4312 | 0.5433 | 0.4331 | 0.4331 | 0.4328 | 0.4271 | 0.4277 |
| 5 | 0.3783 | 0.3514 | 0.3510 | 0.5636 | 0.3481 | 0.3481 | 0.3492 | 0.3483 | 0.3488 |
| 10 | 0.3049 | 0.2881 | 0.2864 | 0.5808 | 0.2803 | 0.2803 | 0.2844 | 0.2811 | 0.2816 |
| 15 | 0.2556 | 0.2269 | 0.2266 | 0.5872 | 0.2193 | 0.2193 | 0.2220 | 0.2177 | 0.2186 |
| 20 | 0.2300 | 0.1839 | 0.1833 | 0.5858 | 0.1759 | 0.1759 | 0.1757 | 0.1737 | 0.1745 |
| 25 | 0.2081 | 0.1557 | 0.1556 | 0.5891 | 0.1329 | 0.1329 | 0.1350 | 0.1263 | 0.1277 |
| mean | 0.3611 | 0.3337 | 0.3329 | 0.5660 | 0.3277 | 0.3277 | 0.3288 | 0.3091 | 0.3095 |

## Headroom: oracle-seeded decoder vs NOMP (official bank, paper-style Pd; 95% CI = paired bootstrap 2000 resamples within the SNR group, seed 0)

| SNR dB | NOMP | oracle-seeded (3 rounds) | gap (oracle - NOMP) [95% CI] | oracle-seeded (10 rounds) | min-residual(NOMP, oracle) | gap (min-res - NOMP) [95% CI] | scenes where oracle residual < NOMP residual | scenes NOMP misses >=1 comp. | of those, oracle all-correct | of those, oracle residual < NOMP residual |
|---|---|---|---|---|---|---|---|---|---|---|
| -10 | 0.2618 | 0.5655 | +0.3037 [+0.2882, +0.3182] | 0.5647 | 0.2630 | +0.0012 [+0.0002, +0.0023] | 7 | 998 | 55 | 0 |
| -5 | 0.5063 | 0.6363 | +0.1300 [+0.1185, +0.1422] | 0.6333 | 0.5083 | +0.0020 [+0.0003, +0.0038] | 52 | 945 | 58 | 0 |
| 0 | 0.6907 | 0.7400 | +0.0493 [+0.0418, +0.0573] | 0.7375 | 0.6942 | +0.0035 [+0.0010, +0.0062] | 83 | 840 | 31 | 1 |
| 5 | 0.8198 | 0.8452 | +0.0253 [+0.0192, +0.0317] | 0.8418 | 0.8265 | +0.0067 [+0.0033, +0.0103] | 121 | 636 | 28 | 6 |
| 10 | 0.8993 | 0.9143 | +0.0150 [+0.0102, +0.0200] | 0.9125 | 0.9083 | +0.0090 [+0.0050, +0.0133] | 211 | 417 | 25 | 15 |
| 15 | 0.9448 | 0.9490 | +0.0042 [+0.0018, +0.0067] | 0.9487 | 0.9478 | +0.0030 [+0.0010, +0.0053] | 263 | 265 | 7 | 4 |
| 20 | 0.9662 | 0.9743 | +0.0082 [+0.0047, +0.0122] | 0.9732 | 0.9737 | +0.0075 [+0.0042, +0.0115] | 309 | 154 | 14 | 12 |
| 25 | 0.9758 | 0.9843 | +0.0085 [+0.0050, +0.0122] | 0.9842 | 0.9840 | +0.0082 [+0.0047, +0.0118] | 437 | 111 | 20 | 20 |
| mean over SNR | 0.7581 | 0.8261 | +0.0680 [+0.0650, +0.0708] | 0.8245 | 0.7632 | +0.0051 [+0.0041, +0.0061] | 1483 | 4366 | 238 | 58 |

(residual = ||Ht - A x_LS||^2 at the decoded (u,v). "min-residual" keeps, per scene, whichever of the NOMP and oracle-seeded (3 rounds) solutions has the lower residual -- the oracle start is used only where the decoder objective itself prefers it, so its gap over NOMP is the search-failure headroom of this objective; the rest of the oracle-seeded gap comes from scenes where the oracle start sits in a local optimum near the truth that fits the data worse than the NOMP solution, i.e. the objective (noise/impairments) rather than the search is the limit.)


## Latency (CPU, single thread)

| what | batch | median ms / call | p10-p90 ms | median ms / scene |
|---|---|---|---|---|
| (a) NOMP greedy, mine | 1 | 8.53 | 5.01-12.68 | 8.530 |
| (a) NOMP greedy, mine | 256 | 379.33 | 308.73-457.23 | 1.482 |
| (a) NOMP greedy, notebook nomp_greedy | 1 | 11.69 | 7.08-19.57 | 11.694 |
| (a) NOMP greedy, notebook nomp_greedy | 256 | 814.92 | 671.34-1093.70 | 3.183 |
| (c) CNN forward only | 1 | 17.63 | 15.41-23.25 | 17.631 |
| (c) CNN forward only | 256 | 1111.35 | 996.29-1304.87 | 4.341 |
| (b) CNN forward + heat-seeded decode | 1 | 24.71 | 17.93-33.02 | 24.707 |
| (b) CNN forward + heat-seeded decode | 256 | 2334.13 | 1757.48-2803.03 | 9.118 |

## Commands (run from this folder, in this order)

```
python check_metric.py > check_metric.log
python check_ht.py    > check_ht.log
python run_nomp.py    > run_nomp.log
python fill_missing.py > fill_missing.log
python tables.py      > tables.log
python latency.py     > latency.log
python make_report.py
```
Seeds: bootstrap `np.random.default_rng(0)`; latency scene draw `np.random.default_rng(0)`; decoders are deterministic.


---

## SOURCE FILE: stress/RESULTS.md
(original path: paper/evidence/deep_research/stress/RESULTS.md)

# Stress tests: where does NOMP break?

Folder `paper/evidence/deep_research/stress/`. Every number below is printed by a script in this folder (stdout in the `.log` next to it); this file is generated by `report.py` from `parts/*.json`, `m7_results.json`, `sanity_clean.json`. Large arrays are in `cache/` (gitignored). No existing file was modified; nothing was committed.

## Setup

* **Simulator** `stress_sim.py` (own module; `iabr2_sim.py` untouched). Base scenes use the exact draw order of `iabr2_sim.simulate` / v1 `make_standard_bank` (angles from the original sampler, alpha ~ CN(0,1/L) sorted, M3 uniform draws, noise CN(0, 10^(-SNR/10)) per beam measurement). The forward model, in order: steering (ideal ULA, or M2 position errors, or M8 spherical wavefront) -> H -> C_r H C_t^T (M1) -> W = diag(D_r) Wq, F = diag(D_t) Fq (M3 per-antenna gain/phase, M4 quantised phase shifters) -> Y = W^H H F + Z -> Y * exp(j Phi) (M6) -> ADC (M5/M5c). Decoders always assume the ideal model: Hant = W_IDEAL Y F_IDEAL^H.
* **Severities**: M1 coupling rho in {0.05,0.1,0.2,0.3} (C[i,i+-1] = rho e^{j th1}, C[i,i+-2] = rho/2 e^{j th2}, th ~ U(0,2pi) per scene, independent Rx/Tx); M2 element positions n + delta_n, delta_n ~ N(0, sigma^2) half-wavelengths, sigma in {0.02,0.05,0.1,0.2}, both arrays; M3 per-antenna phase U(+-20/30/45 deg), gain U(+-6 dB), phase 30 deg + gain 4 dB (the existing model, outside the CNN training range of 8 deg / 3 dB); M4 phase shifters of b in {4,3,2,1} bits (DFT phase index rounded to the nearest multiple of 2^(4-b), ties up; b=4 is bit-identical to ideal); M5 ADC b in {4,3,2,1} bits, mid-rise on Re/Im, per-scene **peak** AGC (full scale = scene max of |Re|,|Im|; no clipping); M5c the same with full scale = 3 x RMS (the task's suggestion; the beamspace peak/RMS ratio is about 12, so this clips the strongest beams: a clipping test more than a resolution test); M6 per-measurement phase noise sigma in {5,10,20,30} deg; M8 near field (spherical wavefront, 28 GHz, lambda/2 spacing, same range r for every path at both arrays, r in {2,1,0.5} m; Fraunhofer distance of the 16-element array ~ 1.2 m).
* **Banks**: L=3, SNR 0 and 15 dB, 500 scenes each; base seeds 5000 (SNR 0) and 5015 (SNR 15). The clean bank and every impaired bank of the same SNR share the same scenes (angles, gains, noise); impairment draws come from `default_rng([seed, code])` and are reused across severities. So "NOMP degradation" is a paired difference on identical scenes. "dist" = 10 log10(mean|Y_imp - Y_clean|^2 / mean|W^H H F|^2), the impairment power relative to the signal.
* **Methods** (all on the same Y): NOMP greedy (known L) on Hant; NOMP + self-calibration SC=(1,5); IABR-Net heat-seeded = decode(Hc, L, heat, "heat", SC); IABR-v2 dual = decode(Hc, L, heat, "dual", SC); network only = parabolic_heat_decode(heat, L); oracle-seeded = cyclic Newton re-estimation (3 rounds) from the true (u,v) on Hant. Decoder from notebook_src.py slice [527:647] via new_results/common.py; CNN IABRv2(32,10,32) final.pt on CPU.
* **Metrics**: paper-style Pd (|err| <= 1 deg per angle component; scenes with < L detections dropped), strict Pd (they count as misses), RMSE over detected components; 95% CI = paired bootstrap, 2000 resamples (single SNR group per bank), seed 0, same indices for all methods and for the matching clean bank.

## Sanity checks

From `check_sim.log`:

```
1. reproduction of stored v1 banks (seed, L=3, n=500)
   phase_d0_snr0    seed 1000: max|Y - stored| = 9.45e-07 (max|Y| 22.3); max|psi diff| 1.2e-07, max|phi diff| 1.2e-07
   phase_d0_snr15   seed 1015: max|Y - stored| = 9.45e-07 (max|Y| 23.1); max|psi diff| 1.2e-07, max|phi diff| 1.2e-07
   phase_d5_snr0    seed 1050: max|Y - stored| = 8.79e-07 (max|Y| 23.6); max|psi diff| 1.2e-07, max|phi diff| 1.2e-07
   gain_g4_snr15    seed 2055: max|Y - stored| = 1.12e-06 (max|Y| 27.4); max|psi diff| 1.2e-07, max|phi diff| 1.2e-07
2. bit-identity with iabr2_sim.simulate (same rng)
   clean None: max|diff| = 0.0e+00, identical: True
   M3 (30.0, 4.0): max|diff| = 0.0e+00, identical: True
3. zero-severity limits (base seed 5, n=64, SNR 15)
   M4 sev=4: max|Y - Y_clean| = 0.00e+00  (exactly identical)
   M1 sev=0.0: max|Y - Y_clean| = 0.00e+00  (exactly identical)
   M2 sev=0.0: max|Y - Y_clean| = 0.00e+00  (exactly identical)
   M6 sev=0.0: max|Y - Y_clean| = 0.00e+00  (exactly identical)
   M8 sev=1000000000.0: max|Y - Y_clean| = 2.73e-09
   M5 sev=20: max|Y - Y_clean| = 2.25e-05
   M5c sev=20: max|Y - Y_clean| = 1.60e+01
4. quantised codebooks
   b=4: W row n=1 phase index (x 2pi/16): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]; rank W 16, rank F 16; ||Wq - W||_F/||W||_F = 0.000; max distinct-column count W 16
   b=3: W row n=1 phase index (x 2pi/16): [0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14, 0]; rank W 16, rank F 16; ||Wq - W||_F/||W||_F = 0.195; max distinct-column count W 16
   b=2: W row n=1 phase index (x 2pi/16): [0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0]; rank W 16, rank F 16; ||Wq - W||_F/||W||_F = 0.430; max distinct-column count W 16
   b=1: W row n=1 phase index (x 2pi/16): [0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0]; rank W 12, rank F 12; ||Wq - W||_F/||W||_F = 0.834; max distinct-column count W 16
5. CFAR threshold on noise-only scenes (rule (a) of M7)
   tau / sigma^2 = -ln(1 - (1-Pfa)^(1/N)) = 10.1453  (N=256, Pfa=1e-2)
   SNR  0: noise var in Hant 0.9990 (sigma^2 1.0000); realised Pfa 16x16 grid 0.0104, 4x oversampled grid 0.0741  (20000 noise-only scenes)
   SNR 15: noise var in Hant 0.0316 (sigma^2 0.0316); realised Pfa 16x16 grid 0.0105, 4x oversampled grid 0.0723  (20000 noise-only scenes)
6. timing, one 500-scene bank (L=3, SNR 15, clean) through all six methods
   8.0 s
   NOMP            Pd 0.9430 strict 0.9430 rmse 0.2165
   NOMP+selfcal    Pd 0.9457 strict 0.9457 rmse 0.2227
   IABR-Net heat   Pd 0.9307 strict 0.9307 rmse 0.2224
   IABR-v2 dual    Pd 0.9400 strict 0.9400 rmse 0.2252
   network only    Pd 0.4483 strict 0.4483 rmse 0.5806
   oracle-seeded   Pd 0.9547 strict 0.9547 rmse 0.2115
```

From `sanity_clean.log` (A: the pipeline re-run on the regenerated existing banks; B: the new impairment-free stress bank vs the existing bank, unpaired, independent bootstraps):

| bank | method | existing Pd | re-run Pd (A) | scenes agreeing (A) | new clean bank Pd (B) | new - existing [95% CI] | within CI |
|---|---|---|---|---|---|---|---|
| phase_d0_snr0 | NOMP | 0.682 | 0.682 | 1.000 | 0.690 | +0.008 [-0.021, +0.036] | yes |
| phase_d0_snr0 | NOMP+selfcal | 0.681 | 0.681 | 1.000 | 0.690 | +0.008 [-0.020, +0.037] | yes |
| phase_d0_snr0 | IABR-v2 dual | 0.684 | 0.684 | 1.000 | 0.690 | +0.006 [-0.023, +0.034] | yes |
| phase_d0_snr0 | IABR-Net heat | 0.680 | 0.680 | 1.000 | 0.685 | +0.004 [-0.025, +0.033] | yes |
| phase_d0_snr0 | network only | 0.549 | 0.549 | 0.986 | 0.535 | -0.013 [-0.043, +0.015] | yes |
| phase_d0_snr15 | NOMP | 0.950 | 0.950 | 1.000 | 0.929 | -0.021 [-0.036, -0.005] | NO |
| phase_d0_snr15 | NOMP+selfcal | 0.947 | 0.947 | 1.000 | 0.931 | -0.016 [-0.032, -0.001] | NO |
| phase_d0_snr15 | IABR-v2 dual | 0.941 | 0.941 | 1.000 | 0.925 | -0.017 [-0.033, -0.001] | NO |
| phase_d0_snr15 | IABR-Net heat | 0.937 | 0.937 | 1.000 | 0.918 | -0.019 [-0.037, -0.001] | NO |
| phase_d0_snr15 | network only | 0.437 | 0.437 | 0.982 | 0.448 | +0.011 [-0.016, +0.035] | yes |

**Reading.** A is exact: the simulator regenerates the existing banks (Y to float32 rounding) and the pipeline reproduces every existing Pd (the network-only rows differ in 1-2% of scenes by > 0.01 deg with identical Pd; the parabolic read-out uses the heatmap directly, and the CPU heatmap differs from the cached one by up to 2.8e-4 (verify/latency.log)). B passes at SNR 0 but fails narrowly at SNR 15 for the four decoders (new bank ~0.02 lower). `seed_spread.py` shows why: across 20 further independent 500-scene banks the existing phase_d0_snr15 bank is above all 20 and the stress clean bank (seed 5015) is near the bottom, i.e. a between-bank sampling difference, not a simulator difference. The stress conclusions use paired differences on identical scenes, which this does not affect.

```
SNR 15 NOMP          : 20 seeds x 500: mean 0.9378, sd 0.0055, min 0.9237, max 0.9470; existing phase_d0 0.9497 (rank 20/20 below), stress clean 0.9290 (rank 1/20 below)
SNR 15 IABR-Net heat : 20 seeds x 500: mean 0.9249, sd 0.0068, min 0.9063, max 0.9353; existing phase_d0 0.9370 (rank 20/20 below), stress clean 0.9183 (rank 2/20 below)
SNR 15 pooled 10,000 scenes: NOMP 0.9378, IABR-Net heat 0.9249, heat - NOMP -0.0129
SNR  0 NOMP          : 20 seeds x 500: mean 0.6944, sd 0.0122, min 0.6663, max 0.7213; existing phase_d0 0.6817 (rank 2/20 below), stress clean 0.6897 (rank 6/20 below)
SNR  0 IABR-Net heat : 20 seeds x 500: mean 0.6893, sd 0.0117, min 0.6650, max 0.7167; existing phase_d0 0.6803 (rank 4/20 below), stress clean 0.6847 (rank 6/20 below)
SNR  0 pooled 10,000 scenes: NOMP 0.6944, IABR-Net heat 0.6893, heat - NOMP -0.0051
```

## M1: mutual coupling (rho)

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 15 | -18.3 | 0.927 [0.915, 0.939] | 0.931 [0.919, 0.942] | 0.919 [0.906, 0.932] | 0.924 [0.912, 0.936] | 0.448 [0.430, 0.466] | 0.936 [0.925, 0.946] | -0.002 [-0.006, +0.002] |
| 0.1 | 15 | -12.2 | 0.923 [0.911, 0.934] | 0.923 [0.911, 0.934] | 0.911 [0.898, 0.924] | 0.915 [0.903, 0.928] | 0.449 [0.431, 0.467] | 0.932 [0.922, 0.942] | -0.006 [-0.012, +0.000] |
| 0.2 | 15 | -6.1 | 0.907 [0.894, 0.919] | 0.909 [0.895, 0.921] | 0.900 [0.886, 0.915] | 0.904 [0.891, 0.917] | 0.462 [0.443, 0.480] | 0.918 [0.907, 0.929] | -0.022 [-0.030, -0.014] |
| 0.3 | 15 | -2.3 | 0.867 [0.850, 0.882] | 0.877 [0.861, 0.891] | 0.884 [0.869, 0.898] | 0.880 [0.865, 0.894] | 0.480 [0.462, 0.498] | 0.889 [0.876, 0.903] | -0.062 [-0.074, -0.051] |
| 0.05 | 0 | -18.5 | 0.690 [0.670, 0.708] | 0.689 [0.669, 0.707] | 0.682 [0.662, 0.701] | 0.687 [0.667, 0.706] | 0.538 [0.518, 0.557] | 0.747 [0.730, 0.764] | +0.000 [-0.007, +0.007] |
| 0.1 | 0 | -12.4 | 0.687 [0.668, 0.706] | 0.686 [0.667, 0.705] | 0.679 [0.658, 0.698] | 0.682 [0.662, 0.702] | 0.535 [0.515, 0.554] | 0.745 [0.727, 0.761] | -0.003 [-0.012, +0.006] |
| 0.2 | 0 | -6.2 | 0.682 [0.661, 0.701] | 0.682 [0.661, 0.701] | 0.673 [0.652, 0.692] | 0.678 [0.657, 0.697] | 0.521 [0.501, 0.540] | 0.744 [0.726, 0.761] | -0.008 [-0.022, +0.005] |
| 0.3 | 0 | -2.4 | 0.666 [0.644, 0.686] | 0.665 [0.643, 0.686] | 0.660 [0.638, 0.681] | 0.662 [0.641, 0.683] | 0.497 [0.477, 0.517] | 0.737 [0.718, 0.754] | -0.024 [-0.041, -0.008] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 15 | **-0.008 [-0.016, -0.001]** | -0.003 [-0.009, +0.003] | **-0.012 [-0.019, -0.005]** | **-0.006 [-0.011, -0.002]** | **-0.479 [-0.499, -0.459]** | +0.003 [-0.001, +0.008] | **+0.009 [+0.004, +0.014]** |
| 0.1 | 15 | **-0.012 [-0.019, -0.004]** | **-0.007 [-0.014, -0.001]** | **-0.012 [-0.019, -0.005]** | **-0.008 [-0.012, -0.003]** | **-0.473 [-0.493, -0.454]** | +0.000 [-0.005, +0.006] | **+0.009 [+0.004, +0.015]** |
| 0.2 | 15 | -0.007 [-0.016, +0.002] | -0.003 [-0.010, +0.005] | **-0.009 [-0.017, -0.002]** | **-0.005 [-0.010, -0.000]** | **-0.445 [-0.465, -0.425]** | +0.002 [-0.004, +0.008] | **+0.011 [+0.006, +0.017]** |
| 0.3 | 15 | **+0.017 [+0.007, +0.028]** | **+0.013 [+0.005, +0.023]** | +0.007 [-0.002, +0.016] | +0.003 [-0.003, +0.011] | **-0.387 [-0.408, -0.365]** | **+0.010 [+0.003, +0.017]** | **+0.023 [+0.015, +0.031]** |
| 0.05 | 0 | **-0.008 [-0.015, -0.000]** | -0.003 [-0.007, +0.002] | -0.007 [-0.014, +0.000] | -0.002 [-0.006, +0.002] | **-0.152 [-0.169, -0.134]** | -0.001 [-0.002, +0.000] | **+0.057 [+0.046, +0.069]** |
| 0.1 | 0 | **-0.008 [-0.016, -0.001]** | **-0.005 [-0.009, -0.000]** | **-0.007 [-0.015, -0.000]** | -0.004 [-0.009, +0.000] | **-0.152 [-0.170, -0.135]** | -0.001 [-0.002, +0.000] | **+0.058 [+0.046, +0.070]** |
| 0.2 | 0 | **-0.009 [-0.016, -0.002]** | -0.004 [-0.009, +0.002] | **-0.009 [-0.016, -0.002]** | -0.004 [-0.009, +0.002] | **-0.161 [-0.179, -0.142]** | +0.000 [-0.001, +0.001] | **+0.063 [+0.050, +0.075]** |
| 0.3 | 0 | -0.006 [-0.013, +0.001] | -0.004 [-0.009, +0.002] | -0.005 [-0.012, +0.002] | -0.003 [-0.008, +0.002] | **-0.169 [-0.187, -0.150]** | -0.001 [-0.003, +0.001] | **+0.071 [+0.058, +0.084]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| 0.05 | 15 | 0.927 / 0.231 | 0.931 / 0.236 | 0.919 / 0.244 | 0.924 / 0.243 | 0.448 / 0.583 | 0.936 / 0.229 |
| 0.1 | 15 | 0.923 / 0.243 | 0.923 / 0.241 | 0.911 / 0.245 | 0.915 / 0.243 | 0.449 / 0.588 | 0.932 / 0.241 |
| 0.2 | 15 | 0.907 / 0.283 | 0.909 / 0.282 | 0.900 / 0.284 | 0.904 / 0.286 | 0.462 / 0.586 | 0.918 / 0.280 |
| 0.3 | 15 | 0.867 / 0.325 | 0.877 / 0.334 | 0.884 / 0.338 | 0.880 / 0.337 | 0.480 / 0.582 | 0.889 / 0.325 |
| 0.05 | 0 | 0.690 / 0.424 | 0.689 / 0.423 | 0.682 / 0.422 | 0.687 / 0.421 | 0.538 / 0.544 | 0.747 / 0.414 |
| 0.1 | 0 | 0.687 / 0.421 | 0.686 / 0.422 | 0.679 / 0.423 | 0.682 / 0.420 | 0.535 / 0.546 | 0.745 / 0.413 |
| 0.2 | 0 | 0.682 / 0.433 | 0.682 / 0.434 | 0.673 / 0.434 | 0.678 / 0.435 | 0.521 / 0.543 | 0.744 / 0.425 |
| 0.3 | 0 | 0.666 / 0.440 | 0.665 / 0.441 | 0.660 / 0.443 | 0.662 / 0.442 | 0.497 / 0.548 | 0.737 / 0.431 |

## M2: antenna position error (sigma, lambda/2 units)

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| 0.02 | 15 | -24.3 | 0.916 [0.904, 0.927] | 0.915 [0.903, 0.926] | 0.903 [0.889, 0.916] | 0.907 [0.894, 0.919] | 0.448 [0.429, 0.466] | 0.924 [0.913, 0.934] | -0.013 [-0.020, -0.006] |
| 0.05 | 15 | -16.4 | 0.871 [0.856, 0.885] | 0.869 [0.855, 0.883] | 0.862 [0.847, 0.877] | 0.864 [0.850, 0.879] | 0.467 [0.447, 0.485] | 0.883 [0.870, 0.895] | -0.058 [-0.069, -0.047] |
| 0.1 | 15 | -10.5 | 0.780 [0.762, 0.799] | 0.778 [0.760, 0.795] | 0.787 [0.770, 0.805] | 0.778 [0.759, 0.795] | 0.509 [0.490, 0.526] | 0.809 [0.793, 0.826] | -0.149 [-0.165, -0.132] |
| 0.2 | 15 | -4.8 | 0.627 [0.606, 0.647] | 0.626 [0.606, 0.646] | 0.612 [0.590, 0.633] | 0.627 [0.606, 0.647] | 0.471 [0.451, 0.491] | 0.689 [0.670, 0.707] | -0.302 [-0.322, -0.283] |
| 0.02 | 0 | -24.2 | 0.688 [0.669, 0.707] | 0.687 [0.668, 0.707] | 0.684 [0.663, 0.704] | 0.688 [0.668, 0.707] | 0.537 [0.517, 0.557] | 0.745 [0.727, 0.761] | -0.001 [-0.008, +0.006] |
| 0.05 | 0 | -16.2 | 0.672 [0.652, 0.691] | 0.671 [0.652, 0.690] | 0.659 [0.638, 0.681] | 0.667 [0.647, 0.687] | 0.537 [0.517, 0.557] | 0.730 [0.713, 0.747] | -0.018 [-0.028, -0.008] |
| 0.1 | 0 | -10.3 | 0.625 [0.604, 0.646] | 0.624 [0.603, 0.644] | 0.617 [0.597, 0.638] | 0.621 [0.600, 0.641] | 0.530 [0.510, 0.550] | 0.695 [0.677, 0.712] | -0.065 [-0.078, -0.052] |
| 0.2 | 0 | -4.7 | 0.518 [0.499, 0.538] | 0.518 [0.499, 0.538] | 0.508 [0.488, 0.528] | 0.517 [0.498, 0.537] | 0.448 [0.430, 0.468] | 0.622 [0.602, 0.641] | -0.171 [-0.189, -0.153] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| 0.02 | 15 | **-0.013 [-0.020, -0.007]** | **-0.009 [-0.015, -0.002]** | **-0.012 [-0.019, -0.006]** | **-0.008 [-0.013, -0.003]** | **-0.468 [-0.488, -0.449]** | -0.001 [-0.005, +0.004] | **+0.009 [+0.004, +0.014]** |
| 0.05 | 15 | **-0.009 [-0.016, -0.002]** | -0.006 [-0.013, +0.000] | **-0.007 [-0.013, -0.002]** | **-0.004 [-0.008, -0.000]** | **-0.404 [-0.425, -0.384]** | -0.002 [-0.008, +0.004] | **+0.012 [+0.006, +0.019]** |
| 0.1 | 15 | +0.007 [-0.002, +0.016] | -0.003 [-0.010, +0.004] | **+0.009 [+0.003, +0.017]** | -0.000 [-0.005, +0.003] | **-0.272 [-0.293, -0.252]** | -0.002 [-0.009, +0.005] | **+0.029 [+0.020, +0.038]** |
| 0.2 | 15 | **-0.015 [-0.028, -0.002]** | +0.000 [-0.005, +0.005] | **-0.014 [-0.028, -0.001]** | +0.001 [-0.004, +0.005] | **-0.156 [-0.177, -0.134]** | -0.001 [-0.003, +0.001] | **+0.062 [+0.051, +0.073]** |
| 0.02 | 0 | -0.005 [-0.012, +0.002] | -0.000 [-0.005, +0.005] | -0.004 [-0.011, +0.003] | +0.001 [-0.004, +0.006] | **-0.151 [-0.169, -0.133]** | -0.001 [-0.003, +0.000] | **+0.056 [+0.045, +0.068]** |
| 0.05 | 0 | **-0.012 [-0.019, -0.005]** | **-0.005 [-0.010, -0.000]** | **-0.012 [-0.019, -0.005]** | -0.004 [-0.009, +0.000] | **-0.134 [-0.152, -0.116]** | -0.001 [-0.002, +0.000] | **+0.059 [+0.047, +0.070]** |
| 0.1 | 0 | **-0.007 [-0.014, -0.001]** | -0.004 [-0.008, +0.000] | -0.006 [-0.013, +0.000] | -0.003 [-0.007, +0.002] | **-0.094 [-0.112, -0.077]** | -0.001 [-0.003, +0.000] | **+0.070 [+0.058, +0.084]** |
| 0.2 | 0 | **-0.010 [-0.018, -0.003]** | -0.001 [-0.005, +0.003] | **-0.010 [-0.018, -0.003]** | -0.001 [-0.005, +0.003] | **-0.070 [-0.086, -0.053]** | +0.000 [-0.001, +0.001] | **+0.103 [+0.088, +0.119]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| 0.02 | 15 | 0.916 / 0.245 | 0.915 / 0.245 | 0.903 / 0.247 | 0.907 / 0.247 | 0.448 / 0.583 | 0.924 / 0.243 |
| 0.05 | 15 | 0.871 / 0.290 | 0.869 / 0.293 | 0.862 / 0.292 | 0.864 / 0.293 | 0.467 / 0.590 | 0.883 / 0.289 |
| 0.1 | 15 | 0.780 / 0.343 | 0.778 / 0.338 | 0.787 / 0.346 | 0.778 / 0.343 | 0.509 / 0.597 | 0.809 / 0.348 |
| 0.2 | 15 | 0.627 / 0.400 | 0.626 / 0.401 | 0.612 / 0.406 | 0.627 / 0.401 | 0.471 / 0.572 | 0.689 / 0.407 |
| 0.02 | 0 | 0.688 / 0.423 | 0.687 / 0.422 | 0.684 / 0.425 | 0.688 / 0.423 | 0.537 / 0.539 | 0.745 / 0.412 |
| 0.05 | 0 | 0.672 / 0.431 | 0.671 / 0.430 | 0.659 / 0.426 | 0.667 / 0.426 | 0.537 / 0.546 | 0.730 / 0.423 |
| 0.1 | 0 | 0.625 / 0.444 | 0.624 / 0.444 | 0.617 / 0.441 | 0.621 / 0.438 | 0.530 / 0.540 | 0.695 / 0.439 |
| 0.2 | 0 | 0.518 / 0.472 | 0.518 / 0.473 | 0.508 / 0.468 | 0.517 / 0.468 | 0.448 / 0.535 | 0.622 / 0.461 |

## M3: large per-antenna impairment (phase deg max, gain dB max)

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| ph20_g0 | 15 | -11.0 | 0.828 [0.812, 0.844] | 0.842 [0.826, 0.858] | 0.844 [0.827, 0.861] | 0.841 [0.825, 0.858] | 0.503 [0.484, 0.523] | 0.845 [0.831, 0.860] | -0.101 [-0.115, -0.087] |
| ph30_g0 | 15 | -7.6 | 0.745 [0.727, 0.763] | 0.754 [0.735, 0.773] | 0.758 [0.740, 0.777] | 0.755 [0.736, 0.773] | 0.514 [0.493, 0.534] | 0.775 [0.758, 0.792] | -0.184 [-0.201, -0.167] |
| ph45_g0 | 15 | -4.2 | 0.605 [0.584, 0.626] | 0.606 [0.584, 0.626] | 0.586 [0.564, 0.608] | 0.605 [0.583, 0.625] | 0.448 [0.429, 0.468] | 0.661 [0.640, 0.683] | -0.324 [-0.345, -0.303] |
| ph0_g6 | 15 | -3.2 | 0.813 [0.796, 0.829] | 0.815 [0.798, 0.831] | 0.884 [0.868, 0.898] | 0.877 [0.861, 0.891] | 0.558 [0.539, 0.576] | 0.867 [0.852, 0.881] | -0.116 [-0.131, -0.101] |
| ph30_g4 | 15 | -4.4 | 0.701 [0.682, 0.720] | 0.701 [0.681, 0.719] | 0.722 [0.702, 0.741] | 0.726 [0.707, 0.744] | 0.501 [0.480, 0.520] | 0.754 [0.737, 0.772] | -0.228 [-0.246, -0.210] |
| ph20_g0 | 0 | -11.0 | 0.642 [0.622, 0.662] | 0.642 [0.621, 0.661] | 0.631 [0.610, 0.651] | 0.642 [0.622, 0.662] | 0.520 [0.499, 0.540] | 0.703 [0.684, 0.721] | -0.047 [-0.061, -0.034] |
| ph30_g0 | 0 | -7.5 | 0.589 [0.569, 0.609] | 0.589 [0.568, 0.609] | 0.582 [0.561, 0.603] | 0.589 [0.569, 0.609] | 0.491 [0.470, 0.510] | 0.669 [0.649, 0.687] | -0.101 [-0.117, -0.084] |
| ph45_g0 | 0 | -4.2 | 0.483 [0.462, 0.504] | 0.483 [0.462, 0.503] | 0.476 [0.455, 0.496] | 0.484 [0.464, 0.505] | 0.435 [0.415, 0.454] | 0.595 [0.576, 0.614] | -0.207 [-0.226, -0.189] |
| ph0_g6 | 0 | -3.2 | 0.677 [0.658, 0.697] | 0.678 [0.658, 0.698] | 0.677 [0.657, 0.697] | 0.682 [0.662, 0.702] | 0.543 [0.522, 0.562] | 0.750 [0.732, 0.767] | -0.012 [-0.026, +0.001] |
| ph30_g4 | 0 | -4.4 | 0.580 [0.560, 0.601] | 0.581 [0.560, 0.601] | 0.582 [0.562, 0.602] | 0.590 [0.570, 0.609] | 0.493 [0.474, 0.512] | 0.662 [0.643, 0.681] | -0.109 [-0.127, -0.092] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| ph20_g0 | 15 | **+0.016 [+0.007, +0.026]** | **+0.014 [+0.006, +0.022]** | +0.002 [-0.005, +0.009] | -0.001 [-0.004, +0.002] | **-0.324 [-0.345, -0.305]** | **+0.014 [+0.007, +0.022]** | **+0.018 [+0.011, +0.024]** |
| ph30_g0 | 15 | **+0.013 [+0.002, +0.024]** | **+0.009 [+0.003, +0.016]** | +0.004 [-0.006, +0.014] | +0.000 [-0.005, +0.005] | **-0.231 [-0.252, -0.211]** | **+0.009 [+0.004, +0.015]** | **+0.030 [+0.022, +0.039]** |
| ph45_g0 | 15 | **-0.019 [-0.031, -0.007]** | -0.000 [-0.005, +0.004] | **-0.019 [-0.032, -0.008]** | -0.001 [-0.006, +0.004] | **-0.157 [-0.179, -0.135]** | +0.001 [-0.001, +0.003] | **+0.056 [+0.045, +0.067]** |
| ph0_g6 | 15 | **+0.071 [+0.057, +0.085]** | **+0.064 [+0.050, +0.077]** | **+0.069 [+0.055, +0.084]** | **+0.062 [+0.048, +0.075]** | **-0.255 [-0.275, -0.234]** | +0.002 [+0.000, +0.003] | **+0.054 [+0.042, +0.065]** |
| ph30_g4 | 15 | **+0.020 [+0.006, +0.034]** | **+0.024 [+0.014, +0.035]** | **+0.021 [+0.007, +0.034]** | **+0.025 [+0.015, +0.036]** | **-0.201 [-0.223, -0.177]** | -0.001 [-0.002, +0.001] | **+0.053 [+0.042, +0.064]** |
| ph20_g0 | 0 | **-0.012 [-0.019, -0.004]** | +0.000 [-0.004, +0.004] | **-0.011 [-0.018, -0.003]** | +0.001 [-0.003, +0.005] | **-0.122 [-0.140, -0.105]** | -0.001 [-0.002, +0.001] | **+0.061 [+0.049, +0.073]** |
| ph30_g0 | 0 | **-0.007 [-0.014, -0.000]** | +0.000 [-0.004, +0.004] | -0.006 [-0.013, +0.000] | +0.001 [-0.004, +0.005] | **-0.098 [-0.116, -0.081]** | -0.000 [-0.002, +0.001] | **+0.080 [+0.066, +0.092]** |
| ph45_g0 | 0 | -0.007 [-0.014, +0.001] | +0.002 [-0.002, +0.005] | -0.007 [-0.014, +0.001] | +0.002 [-0.002, +0.005] | **-0.048 [-0.064, -0.031]** | +0.000 [-0.001, +0.001] | **+0.112 [+0.097, +0.128]** |
| ph0_g6 | 0 | +0.000 [-0.010, +0.010] | +0.005 [-0.004, +0.014] | -0.001 [-0.011, +0.010] | +0.004 [-0.005, +0.014] | **-0.135 [-0.152, -0.117]** | +0.001 [-0.001, +0.002] | **+0.073 [+0.060, +0.087]** |
| ph30_g4 | 0 | +0.002 [-0.007, +0.011] | **+0.009 [+0.001, +0.017]** | +0.002 [-0.007, +0.011] | **+0.009 [+0.001, +0.017]** | **-0.087 [-0.105, -0.069]** | +0.000 [-0.001, +0.002] | **+0.082 [+0.069, +0.095]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| ph20_g0 | 15 | 0.828 / 0.369 | 0.842 / 0.356 | 0.844 / 0.360 | 0.841 / 0.358 | 0.503 / 0.581 | 0.845 / 0.372 |
| ph30_g0 | 15 | 0.745 / 0.431 | 0.754 / 0.429 | 0.758 / 0.432 | 0.755 / 0.429 | 0.514 / 0.559 | 0.775 / 0.435 |
| ph45_g0 | 15 | 0.605 / 0.496 | 0.606 / 0.495 | 0.586 / 0.499 | 0.605 / 0.497 | 0.448 / 0.551 | 0.661 / 0.492 |
| ph0_g6 | 15 | 0.813 / 0.295 | 0.815 / 0.296 | 0.884 / 0.269 | 0.877 / 0.267 | 0.558 / 0.571 | 0.867 / 0.306 |
| ph30_g4 | 15 | 0.701 / 0.437 | 0.701 / 0.437 | 0.722 / 0.437 | 0.726 / 0.438 | 0.501 / 0.552 | 0.754 / 0.435 |
| ph20_g0 | 0 | 0.642 / 0.463 | 0.642 / 0.462 | 0.631 / 0.460 | 0.642 / 0.463 | 0.520 / 0.541 | 0.703 / 0.453 |
| ph30_g0 | 0 | 0.589 / 0.495 | 0.589 / 0.496 | 0.582 / 0.490 | 0.589 / 0.494 | 0.491 / 0.530 | 0.669 / 0.476 |
| ph45_g0 | 0 | 0.483 / 0.515 | 0.483 / 0.516 | 0.476 / 0.518 | 0.484 / 0.517 | 0.435 / 0.540 | 0.595 / 0.492 |
| ph0_g6 | 0 | 0.677 / 0.417 | 0.678 / 0.417 | 0.677 / 0.422 | 0.682 / 0.420 | 0.543 / 0.542 | 0.750 / 0.413 |
| ph30_g4 | 0 | 0.580 / 0.492 | 0.581 / 0.492 | 0.582 / 0.490 | 0.590 / 0.491 | 0.493 / 0.530 | 0.662 / 0.472 |

## M4: phase-shifter resolution (bits)

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 15 | identical | 0.929 [0.917, 0.940] | 0.931 [0.919, 0.942] | 0.918 [0.905, 0.932] | 0.925 [0.913, 0.936] | 0.448 [0.429, 0.466] | 0.938 [0.928, 0.948] | +0.000 [+0.000, +0.000] |
| 3 | 15 | -12.8 | 0.882 [0.867, 0.896] | 0.886 [0.870, 0.900] | 0.866 [0.849, 0.882] | 0.880 [0.865, 0.895] | 0.450 [0.431, 0.467] | 0.916 [0.905, 0.927] | -0.047 [-0.057, -0.037] |
| 2 | 15 | -5.7 | 0.755 [0.738, 0.772] | 0.757 [0.740, 0.774] | 0.650 [0.632, 0.669] | 0.769 [0.752, 0.787] | 0.407 [0.390, 0.425] | 0.844 [0.830, 0.858] | -0.174 [-0.190, -0.159] |
| 1 | 15 | -0.1 | 0.295 [0.282, 0.308] | 0.295 [0.281, 0.308] | 0.254 [0.239, 0.268] | 0.293 [0.279, 0.307] | 0.202 [0.188, 0.216] | 0.558 [0.539, 0.577] | -0.634 [-0.650, -0.616] |
| 4 | 0 | identical | 0.690 [0.670, 0.709] | 0.690 [0.670, 0.709] | 0.685 [0.664, 0.705] | 0.690 [0.669, 0.709] | 0.535 [0.515, 0.555] | 0.744 [0.726, 0.761] | +0.000 [+0.000, +0.000] |
| 3 | 0 | -12.7 | 0.675 [0.654, 0.694] | 0.674 [0.654, 0.694] | 0.665 [0.645, 0.685] | 0.672 [0.652, 0.691] | 0.532 [0.512, 0.552] | 0.738 [0.720, 0.755] | -0.015 [-0.023, -0.007] |
| 2 | 0 | -5.8 | 0.574 [0.555, 0.595] | 0.574 [0.554, 0.595] | 0.544 [0.523, 0.563] | 0.580 [0.560, 0.601] | 0.469 [0.449, 0.489] | 0.688 [0.669, 0.707] | -0.115 [-0.130, -0.101] |
| 1 | 0 | -0.2 | 0.191 [0.177, 0.205] | 0.192 [0.178, 0.206] | 0.188 [0.174, 0.201] | 0.189 [0.175, 0.204] | 0.169 [0.155, 0.182] | 0.528 [0.507, 0.550] | -0.499 [-0.520, -0.477] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| 4 | 15 | **-0.011 [-0.018, -0.004]** | -0.004 [-0.010, +0.002] | **-0.012 [-0.020, -0.006]** | **-0.006 [-0.011, -0.002]** | **-0.481 [-0.501, -0.462]** | +0.002 [-0.003, +0.006] | **+0.009 [+0.004, +0.015]** |
| 3 | 15 | **-0.016 [-0.029, -0.003]** | -0.002 [-0.010, +0.006] | **-0.019 [-0.031, -0.007]** | **-0.006 [-0.011, -0.000]** | **-0.432 [-0.454, -0.410]** | +0.004 [-0.003, +0.010] | **+0.034 [+0.026, +0.044]** |
| 2 | 15 | **-0.104 [-0.124, -0.086]** | **+0.015 [+0.006, +0.023]** | **-0.107 [-0.126, -0.088]** | **+0.012 [+0.004, +0.020]** | **-0.348 [-0.371, -0.326]** | +0.003 [-0.002, +0.007] | **+0.090 [+0.076, +0.103]** |
| 1 | 15 | **-0.041 [-0.057, -0.026]** | -0.002 [-0.011, +0.007] | **-0.041 [-0.057, -0.025]** | -0.002 [-0.011, +0.007] | **-0.093 [-0.109, -0.077]** | -0.000 [-0.002, +0.001] | **+0.263 [+0.244, +0.281]** |
| 4 | 0 | -0.005 [-0.012, +0.002] | +0.000 [-0.005, +0.005] | -0.005 [-0.012, +0.002] | +0.000 [-0.005, +0.005] | **-0.154 [-0.171, -0.137]** | +0.000 [-0.001, +0.001] | **+0.054 [+0.043, +0.066]** |
| 3 | 0 | **-0.009 [-0.016, -0.003]** | -0.003 [-0.007, +0.001] | **-0.009 [-0.015, -0.002]** | -0.002 [-0.006, +0.002] | **-0.143 [-0.161, -0.125]** | -0.001 [-0.002, +0.001] | **+0.063 [+0.052, +0.076]** |
| 2 | 0 | **-0.030 [-0.042, -0.020]** | **+0.006 [+0.001, +0.010]** | **-0.030 [-0.042, -0.020]** | **+0.006 [+0.001, +0.010]** | **-0.105 [-0.124, -0.087]** | +0.000 [-0.002, +0.002] | **+0.113 [+0.098, +0.130]** |
| 1 | 0 | -0.003 [-0.014, +0.007] | -0.002 [-0.008, +0.004] | -0.004 [-0.014, +0.006] | -0.002 [-0.008, +0.003] | **-0.022 [-0.036, -0.009]** | +0.001 [+0.000, +0.002] | **+0.337 [+0.317, +0.358]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| 4 | 15 | 0.929 / 0.226 | 0.931 / 0.231 | 0.918 / 0.234 | 0.925 / 0.235 | 0.448 / 0.582 | 0.938 / 0.226 |
| 3 | 15 | 0.882 / 0.251 | 0.886 / 0.250 | 0.866 / 0.259 | 0.880 / 0.254 | 0.450 / 0.588 | 0.916 / 0.260 |
| 2 | 15 | 0.755 / 0.366 | 0.757 / 0.367 | 0.650 / 0.379 | 0.769 / 0.369 | 0.407 / 0.578 | 0.844 / 0.378 |
| 1 | 15 | 0.295 / 0.496 | 0.295 / 0.496 | 0.254 / 0.482 | 0.293 / 0.493 | 0.202 / 0.534 | 0.558 / 0.492 |
| 4 | 0 | 0.690 / 0.419 | 0.690 / 0.420 | 0.685 / 0.421 | 0.690 / 0.421 | 0.535 / 0.536 | 0.744 / 0.409 |
| 3 | 0 | 0.675 / 0.427 | 0.674 / 0.427 | 0.665 / 0.424 | 0.672 / 0.427 | 0.532 / 0.532 | 0.738 / 0.419 |
| 2 | 0 | 0.574 / 0.443 | 0.574 / 0.444 | 0.544 / 0.441 | 0.580 / 0.445 | 0.469 / 0.532 | 0.688 / 0.442 |
| 1 | 0 | 0.191 / 0.546 | 0.192 / 0.546 | 0.188 / 0.535 | 0.189 / 0.552 | 0.169 / 0.533 | 0.528 / 0.433 |

## M5: ADC resolution (bits), peak AGC

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 15 | -3.8 | 0.773 [0.757, 0.790] | 0.774 [0.758, 0.791] | 0.769 [0.751, 0.786] | 0.776 [0.759, 0.792] | 0.562 [0.544, 0.580] | 0.789 [0.774, 0.804] | -0.156 [-0.171, -0.141] |
| 3 | 15 | 3.1 | 0.504 [0.483, 0.524] | 0.504 [0.482, 0.524] | 0.508 [0.487, 0.528] | 0.510 [0.489, 0.530] | 0.431 [0.411, 0.450] | 0.538 [0.517, 0.557] | -0.425 [-0.446, -0.406] |
| 2 | 15 | 9.7 | 0.263 [0.247, 0.279] | 0.263 [0.247, 0.279] | 0.268 [0.252, 0.285] | 0.268 [0.253, 0.284] | 0.244 [0.229, 0.259] | 0.381 [0.363, 0.400] | -0.666 [-0.684, -0.648] |
| 1 | 15 | 16.1 | 0.179 [0.165, 0.193] | 0.178 [0.165, 0.192] | 0.177 [0.164, 0.191] | 0.179 [0.166, 0.193] | 0.176 [0.163, 0.190] | 0.575 [0.552, 0.596] | -0.750 [-0.766, -0.733] |
| 4 | 0 | -6.2 | 0.663 [0.643, 0.682] | 0.662 [0.643, 0.682] | 0.652 [0.632, 0.673] | 0.660 [0.640, 0.680] | 0.531 [0.511, 0.551] | 0.726 [0.709, 0.744] | -0.027 [-0.038, -0.015] |
| 3 | 0 | 0.8 | 0.588 [0.568, 0.607] | 0.588 [0.568, 0.607] | 0.579 [0.558, 0.599] | 0.586 [0.565, 0.605] | 0.538 [0.518, 0.557] | 0.672 [0.653, 0.690] | -0.102 [-0.118, -0.085] |
| 2 | 0 | 8.4 | 0.356 [0.337, 0.374] | 0.356 [0.337, 0.374] | 0.355 [0.335, 0.373] | 0.359 [0.339, 0.377] | 0.355 [0.337, 0.374] | 0.513 [0.495, 0.532] | -0.333 [-0.356, -0.311] |
| 1 | 0 | 15.4 | 0.169 [0.154, 0.184] | 0.169 [0.155, 0.184] | 0.159 [0.144, 0.174] | 0.170 [0.155, 0.185] | 0.155 [0.141, 0.169] | 0.512 [0.492, 0.532] | -0.521 [-0.543, -0.498] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| 4 | 15 | -0.004 [-0.012, +0.003] | +0.002 [-0.003, +0.008] | -0.005 [-0.013, +0.001] | +0.001 [-0.004, +0.007] | **-0.211 [-0.230, -0.191]** | +0.001 [-0.001, +0.003] | **+0.016 [+0.010, +0.023]** |
| 3 | 15 | +0.004 [-0.002, +0.011] | +0.006 [+0.000, +0.013] | +0.004 [-0.003, +0.012] | +0.006 [+0.000, +0.013] | **-0.073 [-0.090, -0.054]** | +0.000 [-0.002, +0.002] | **+0.035 [+0.026, +0.044]** |
| 2 | 15 | +0.005 [-0.002, +0.012] | +0.005 [-0.000, +0.011] | +0.005 [-0.002, +0.013] | **+0.006 [+0.000, +0.011]** | **-0.019 [-0.029, -0.009]** | -0.000 [-0.002, +0.001] | **+0.118 [+0.101, +0.137]** |
| 1 | 15 | -0.001 [-0.008, +0.005] | +0.001 [-0.004, +0.006] | -0.001 [-0.007, +0.006] | +0.001 [-0.003, +0.006] | -0.002 [-0.010, +0.006] | -0.001 [-0.003, +0.002] | **+0.396 [+0.369, +0.420]** |
| 4 | 0 | **-0.011 [-0.017, -0.004]** | -0.003 [-0.007, +0.001] | **-0.010 [-0.016, -0.004]** | -0.002 [-0.006, +0.002] | **-0.132 [-0.149, -0.116]** | -0.001 [-0.002, +0.000] | **+0.063 [+0.051, +0.076]** |
| 3 | 0 | **-0.009 [-0.016, -0.002]** | -0.002 [-0.006, +0.001] | **-0.010 [-0.016, -0.003]** | -0.003 [-0.007, +0.001] | **-0.050 [-0.065, -0.035]** | +0.000 [+0.000, +0.001] | **+0.084 [+0.072, +0.097]** |
| 2 | 0 | -0.001 [-0.009, +0.006] | +0.002 [-0.002, +0.007] | -0.001 [-0.009, +0.006] | +0.002 [-0.002, +0.007] | -0.001 [-0.015, +0.012] | +0.000 [-0.001, +0.001] | **+0.157 [+0.140, +0.174]** |
| 1 | 0 | **-0.009 [-0.016, -0.002]** | +0.001 [-0.003, +0.006] | **-0.010 [-0.017, -0.002]** | +0.001 [-0.003, +0.005] | **-0.014 [-0.023, -0.004]** | +0.000 [-0.001, +0.002] | **+0.343 [+0.321, +0.365]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| 4 | 15 | 0.773 / 0.407 | 0.774 / 0.408 | 0.769 / 0.407 | 0.776 / 0.408 | 0.562 / 0.562 | 0.789 / 0.407 |
| 3 | 15 | 0.504 / 0.566 | 0.504 / 0.566 | 0.508 / 0.556 | 0.510 / 0.556 | 0.431 / 0.561 | 0.538 / 0.553 |
| 2 | 15 | 0.263 / 0.598 | 0.263 / 0.597 | 0.268 / 0.597 | 0.268 / 0.594 | 0.244 / 0.606 | 0.381 / 0.509 |
| 1 | 15 | 0.179 / 0.600 | 0.178 / 0.598 | 0.177 / 0.595 | 0.179 / 0.594 | 0.176 / 0.582 | 0.575 / 0.332 |
| 4 | 0 | 0.663 / 0.438 | 0.662 / 0.438 | 0.652 / 0.435 | 0.660 / 0.436 | 0.531 / 0.527 | 0.726 / 0.430 |
| 3 | 0 | 0.588 / 0.482 | 0.588 / 0.482 | 0.579 / 0.480 | 0.586 / 0.481 | 0.538 / 0.518 | 0.672 / 0.466 |
| 2 | 0 | 0.356 / 0.546 | 0.356 / 0.546 | 0.355 / 0.547 | 0.359 / 0.546 | 0.355 / 0.549 | 0.513 / 0.481 |
| 1 | 0 | 0.169 / 0.589 | 0.169 / 0.590 | 0.159 / 0.583 | 0.170 / 0.581 | 0.155 / 0.567 | 0.512 / 0.403 |

## M5c: ADC resolution (bits), AGC full scale 3 RMS (clipping)

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 15 | -4.1 | 0.475 [0.456, 0.494] | 0.475 [0.456, 0.493] | 0.459 [0.441, 0.477] | 0.465 [0.447, 0.484] | 0.430 [0.412, 0.449] | 0.499 [0.480, 0.518] | -0.454 [-0.473, -0.434] |
| 3 | 15 | -3.4 | 0.421 [0.402, 0.441] | 0.424 [0.406, 0.443] | 0.426 [0.408, 0.445] | 0.422 [0.403, 0.442] | 0.420 [0.402, 0.438] | 0.445 [0.427, 0.464] | -0.508 [-0.527, -0.488] |
| 2 | 15 | -1.1 | 0.284 [0.268, 0.301] | 0.281 [0.264, 0.297] | 0.285 [0.268, 0.302] | 0.284 [0.268, 0.301] | 0.283 [0.266, 0.300] | 0.329 [0.311, 0.347] | -0.645 [-0.662, -0.625] |
| 1 | 15 | 3.4 | 0.179 [0.165, 0.193] | 0.178 [0.165, 0.192] | 0.178 [0.164, 0.192] | 0.180 [0.166, 0.193] | 0.176 [0.162, 0.190] | 0.575 [0.552, 0.596] | -0.750 [-0.766, -0.733] |
| 4 | 0 | -5.1 | 0.445 [0.425, 0.466] | 0.444 [0.424, 0.464] | 0.443 [0.424, 0.463] | 0.444 [0.424, 0.464] | 0.420 [0.401, 0.439] | 0.508 [0.489, 0.527] | -0.245 [-0.264, -0.226] |
| 3 | 0 | -4.0 | 0.422 [0.403, 0.441] | 0.421 [0.402, 0.441] | 0.424 [0.405, 0.445] | 0.419 [0.399, 0.439] | 0.406 [0.387, 0.424] | 0.494 [0.474, 0.514] | -0.268 [-0.288, -0.248] |
| 2 | 0 | -1.3 | 0.354 [0.334, 0.373] | 0.353 [0.334, 0.373] | 0.348 [0.329, 0.368] | 0.355 [0.335, 0.374] | 0.350 [0.331, 0.369] | 0.453 [0.433, 0.473] | -0.336 [-0.356, -0.315] |
| 1 | 0 | 4.0 | 0.169 [0.154, 0.184] | 0.169 [0.155, 0.184] | 0.159 [0.144, 0.174] | 0.170 [0.155, 0.185] | 0.155 [0.141, 0.169] | 0.512 [0.492, 0.532] | -0.521 [-0.543, -0.498] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| 4 | 15 | **-0.016 [-0.028, -0.003]** | **-0.010 [-0.019, -0.001]** | **-0.016 [-0.028, -0.004]** | **-0.010 [-0.018, -0.002]** | **-0.045 [-0.065, -0.024]** | +0.000 [-0.004, +0.004] | **+0.024 [+0.016, +0.033]** |
| 3 | 15 | +0.005 [-0.004, +0.014] | +0.001 [-0.006, +0.008] | +0.002 [-0.008, +0.011] | -0.002 [-0.010, +0.005] | -0.001 [-0.019, +0.017] | +0.003 [+0.000, +0.006] | **+0.024 [+0.017, +0.033]** |
| 2 | 15 | +0.001 [-0.005, +0.007] | -0.000 [-0.005, +0.005] | +0.004 [-0.002, +0.010] | +0.003 [-0.001, +0.008] | -0.001 [-0.013, +0.010] | **-0.004 [-0.006, -0.001]** | **+0.044 [+0.034, +0.056]** |
| 1 | 15 | -0.001 [-0.007, +0.006] | +0.001 [-0.004, +0.006] | +0.000 [-0.007, +0.007] | +0.002 [-0.003, +0.006] | -0.003 [-0.010, +0.005] | -0.001 [-0.003, +0.002] | **+0.396 [+0.369, +0.420]** |
| 4 | 0 | -0.002 [-0.008, +0.004] | -0.001 [-0.005, +0.002] | -0.000 [-0.006, +0.005] | +0.000 [-0.003, +0.003] | **-0.025 [-0.040, -0.010]** | **-0.001 [-0.003, -0.000]** | **+0.063 [+0.050, +0.076]** |
| 3 | 0 | +0.003 [-0.004, +0.009] | -0.003 [-0.008, +0.002] | +0.003 [-0.003, +0.010] | -0.003 [-0.007, +0.002] | **-0.016 [-0.029, -0.002]** | -0.000 [-0.002, +0.002] | **+0.072 [+0.060, +0.085]** |
| 2 | 0 | -0.006 [-0.012, +0.001] | +0.001 [-0.002, +0.004] | -0.005 [-0.012, +0.001] | +0.001 [-0.001, +0.004] | -0.004 [-0.016, +0.007] | -0.000 [-0.001, +0.001] | **+0.100 [+0.086, +0.113]** |
| 1 | 0 | **-0.009 [-0.016, -0.002]** | +0.001 [-0.003, +0.006] | **-0.010 [-0.017, -0.002]** | +0.001 [-0.003, +0.005] | **-0.013 [-0.022, -0.004]** | +0.000 [-0.001, +0.002] | **+0.343 [+0.321, +0.365]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| 4 | 15 | 0.475 / 0.550 | 0.475 / 0.549 | 0.459 / 0.542 | 0.465 / 0.545 | 0.430 / 0.530 | 0.499 / 0.545 |
| 3 | 15 | 0.421 / 0.566 | 0.424 / 0.565 | 0.426 / 0.572 | 0.422 / 0.569 | 0.420 / 0.514 | 0.445 / 0.565 |
| 2 | 15 | 0.284 / 0.580 | 0.281 / 0.583 | 0.285 / 0.581 | 0.284 / 0.577 | 0.283 / 0.583 | 0.329 / 0.552 |
| 1 | 15 | 0.179 / 0.600 | 0.178 / 0.598 | 0.178 / 0.596 | 0.180 / 0.595 | 0.176 / 0.580 | 0.575 / 0.332 |
| 4 | 0 | 0.445 / 0.557 | 0.444 / 0.556 | 0.443 / 0.558 | 0.444 / 0.557 | 0.420 / 0.535 | 0.508 / 0.531 |
| 3 | 0 | 0.422 / 0.559 | 0.421 / 0.559 | 0.424 / 0.559 | 0.419 / 0.559 | 0.406 / 0.545 | 0.494 / 0.531 |
| 2 | 0 | 0.354 / 0.572 | 0.353 / 0.572 | 0.348 / 0.570 | 0.355 / 0.571 | 0.350 / 0.552 | 0.453 / 0.531 |
| 1 | 0 | 0.169 / 0.589 | 0.169 / 0.590 | 0.159 / 0.583 | 0.170 / 0.582 | 0.155 / 0.569 | 0.512 / 0.403 |

## M6: per-measurement phase noise (sigma deg)

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 15 | -20.8 | 0.924 [0.911, 0.935] | 0.924 [0.912, 0.936] | 0.916 [0.902, 0.929] | 0.919 [0.907, 0.931] | 0.446 [0.427, 0.464] | 0.934 [0.923, 0.944] | -0.005 [-0.010, -0.001] |
| 10 | 15 | -14.8 | 0.910 [0.897, 0.922] | 0.909 [0.895, 0.921] | 0.908 [0.894, 0.922] | 0.909 [0.895, 0.922] | 0.456 [0.438, 0.474] | 0.930 [0.920, 0.941] | -0.019 [-0.027, -0.011] |
| 20 | 15 | -8.9 | 0.850 [0.834, 0.865] | 0.845 [0.829, 0.861] | 0.842 [0.825, 0.858] | 0.846 [0.829, 0.862] | 0.457 [0.436, 0.477] | 0.895 [0.884, 0.907] | -0.079 [-0.093, -0.066] |
| 30 | 15 | -5.5 | 0.757 [0.740, 0.775] | 0.746 [0.727, 0.763] | 0.741 [0.722, 0.760] | 0.756 [0.737, 0.774] | 0.444 [0.424, 0.463] | 0.830 [0.816, 0.844] | -0.172 [-0.189, -0.155] |
| 5 | 0 | -18.2 | 0.684 [0.664, 0.704] | 0.684 [0.664, 0.704] | 0.680 [0.660, 0.700] | 0.685 [0.665, 0.704] | 0.530 [0.510, 0.549] | 0.741 [0.724, 0.759] | -0.005 [-0.010, -0.000] |
| 10 | 0 | -12.2 | 0.683 [0.662, 0.702] | 0.684 [0.663, 0.703] | 0.678 [0.658, 0.698] | 0.682 [0.661, 0.702] | 0.531 [0.512, 0.551] | 0.741 [0.722, 0.758] | -0.007 [-0.015, +0.001] |
| 20 | 0 | -6.3 | 0.644 [0.624, 0.664] | 0.642 [0.622, 0.662] | 0.649 [0.628, 0.669] | 0.644 [0.624, 0.664] | 0.521 [0.500, 0.541] | 0.720 [0.701, 0.739] | -0.046 [-0.059, -0.033] |
| 30 | 0 | -2.9 | 0.580 [0.560, 0.601] | 0.579 [0.558, 0.600] | 0.585 [0.564, 0.606] | 0.581 [0.560, 0.602] | 0.486 [0.465, 0.507] | 0.676 [0.656, 0.695] | -0.109 [-0.126, -0.094] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| 5 | 15 | **-0.008 [-0.016, -0.001]** | -0.004 [-0.010, +0.002] | **-0.009 [-0.016, -0.003]** | **-0.005 [-0.009, -0.001]** | **-0.478 [-0.497, -0.458]** | +0.001 [-0.005, +0.006] | **+0.010 [+0.005, +0.016]** |
| 10 | 15 | -0.002 [-0.011, +0.007] | -0.001 [-0.008, +0.006] | -0.001 [-0.009, +0.007] | -0.000 [-0.006, +0.005] | **-0.454 [-0.474, -0.433]** | -0.001 [-0.006, +0.004] | **+0.020 [+0.014, +0.028]** |
| 20 | 15 | -0.008 [-0.022, +0.006] | -0.004 [-0.013, +0.006] | -0.003 [-0.015, +0.009] | +0.001 [-0.005, +0.008] | **-0.393 [-0.418, -0.369]** | -0.005 [-0.012, +0.002] | **+0.046 [+0.036, +0.056]** |
| 30 | 15 | -0.016 [-0.034, +0.001] | -0.001 [-0.012, +0.010] | -0.005 [-0.021, +0.012] | **+0.010 [+0.001, +0.019]** | **-0.313 [-0.338, -0.290]** | **-0.011 [-0.020, -0.003]** | **+0.073 [+0.060, +0.086]** |
| 5 | 0 | -0.004 [-0.011, +0.003] | +0.001 [-0.004, +0.006] | -0.004 [-0.011, +0.003] | +0.001 [-0.004, +0.006] | **-0.154 [-0.171, -0.137]** | +0.000 [-0.001, +0.001] | **+0.057 [+0.045, +0.069]** |
| 10 | 0 | -0.005 [-0.011, +0.002] | -0.001 [-0.006, +0.004] | -0.006 [-0.012, +0.001] | -0.002 [-0.007, +0.003] | **-0.151 [-0.168, -0.134]** | +0.001 [-0.000, +0.002] | **+0.058 [+0.047, +0.070]** |
| 20 | 0 | +0.006 [-0.003, +0.014] | +0.001 [-0.005, +0.007] | +0.007 [-0.002, +0.016] | +0.002 [-0.004, +0.008] | **-0.122 [-0.140, -0.105]** | -0.001 [-0.003, +0.000] | **+0.076 [+0.063, +0.090]** |
| 30 | 0 | +0.004 [-0.005, +0.014] | +0.001 [-0.005, +0.006] | +0.006 [-0.004, +0.016] | +0.002 [-0.004, +0.008] | **-0.095 [-0.113, -0.077]** | -0.001 [-0.005, +0.002] | **+0.095 [+0.081, +0.109]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| 5 | 15 | 0.924 / 0.227 | 0.924 / 0.232 | 0.916 / 0.236 | 0.919 / 0.236 | 0.446 / 0.583 | 0.934 / 0.224 |
| 10 | 15 | 0.910 / 0.242 | 0.909 / 0.247 | 0.908 / 0.253 | 0.909 / 0.252 | 0.456 / 0.586 | 0.930 / 0.242 |
| 20 | 15 | 0.850 / 0.286 | 0.845 / 0.296 | 0.842 / 0.304 | 0.846 / 0.296 | 0.457 / 0.584 | 0.895 / 0.292 |
| 30 | 15 | 0.757 / 0.360 | 0.746 / 0.364 | 0.741 / 0.369 | 0.756 / 0.369 | 0.444 / 0.568 | 0.830 / 0.365 |
| 5 | 0 | 0.684 / 0.421 | 0.684 / 0.421 | 0.680 / 0.422 | 0.685 / 0.422 | 0.530 / 0.532 | 0.741 / 0.412 |
| 10 | 0 | 0.683 / 0.427 | 0.684 / 0.427 | 0.678 / 0.427 | 0.682 / 0.427 | 0.531 / 0.536 | 0.741 / 0.420 |
| 20 | 0 | 0.644 / 0.441 | 0.642 / 0.439 | 0.649 / 0.440 | 0.644 / 0.440 | 0.521 / 0.546 | 0.720 / 0.433 |
| 30 | 0 | 0.580 / 0.456 | 0.579 / 0.456 | 0.585 / 0.462 | 0.581 / 0.462 | 0.486 / 0.544 | 0.676 / 0.446 |

## M8: near field (range m, 28 GHz)

Paper-style Pd [95% CI]. "NOMP degr." = NOMP Pd minus NOMP Pd on the matching clean bank (same scenes), paired CI.

| severity | SNR | dist (dB) | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded | NOMP degr. |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 15 | -21.4 | 0.924 [0.911, 0.935] | 0.926 [0.912, 0.937] | 0.914 [0.900, 0.927] | 0.917 [0.904, 0.930] | 0.449 [0.430, 0.467] | 0.934 [0.923, 0.944] | -0.005 [-0.010, -0.001] |
| 1 | 15 | -15.4 | 0.909 [0.896, 0.920] | 0.909 [0.895, 0.921] | 0.910 [0.895, 0.924] | 0.911 [0.897, 0.923] | 0.468 [0.450, 0.485] | 0.926 [0.915, 0.936] | -0.020 [-0.028, -0.013] |
| 0.5 | 15 | -9.5 | 0.862 [0.846, 0.877] | 0.867 [0.852, 0.883] | 0.791 [0.770, 0.810] | 0.867 [0.851, 0.882] | 0.399 [0.380, 0.419] | 0.906 [0.894, 0.918] | -0.067 [-0.081, -0.055] |
| 2 | 0 | -21.5 | 0.688 [0.669, 0.707] | 0.688 [0.668, 0.707] | 0.682 [0.662, 0.703] | 0.687 [0.667, 0.706] | 0.533 [0.513, 0.553] | 0.743 [0.725, 0.759] | -0.002 [-0.007, +0.004] |
| 1 | 0 | -15.5 | 0.681 [0.661, 0.700] | 0.682 [0.663, 0.702] | 0.675 [0.654, 0.695] | 0.680 [0.661, 0.699] | 0.531 [0.510, 0.551] | 0.740 [0.722, 0.757] | -0.009 [-0.016, -0.001] |
| 0.5 | 0 | -9.6 | 0.663 [0.642, 0.683] | 0.663 [0.642, 0.683] | 0.657 [0.637, 0.677] | 0.660 [0.640, 0.680] | 0.514 [0.494, 0.534] | 0.727 [0.709, 0.744] | -0.027 [-0.037, -0.016] |

Paired differences in paper-style Pd [95% CI] (bold = CI excludes 0):

| severity | SNR | IABR-Net heat - NOMP | IABR-v2 dual - NOMP | IABR-Net heat - NOMP+selfcal | IABR-v2 dual - NOMP+selfcal | network only - NOMP | NOMP+selfcal - NOMP | oracle-seeded - NOMP |
|---|---|---|---|---|---|---|---|---|
| 2 | 15 | **-0.010 [-0.017, -0.002]** | -0.006 [-0.013, +0.001] | **-0.012 [-0.019, -0.005]** | **-0.008 [-0.013, -0.004]** | **-0.474 [-0.495, -0.453]** | +0.002 [-0.004, +0.008] | **+0.010 [+0.005, +0.016]** |
| 1 | 15 | +0.001 [-0.008, +0.010] | +0.002 [-0.005, +0.009] | +0.001 [-0.007, +0.009] | +0.002 [-0.003, +0.007] | **-0.441 [-0.461, -0.420]** | +0.000 [-0.006, +0.007] | **+0.017 [+0.011, +0.024]** |
| 0.5 | 15 | **-0.071 [-0.090, -0.052]** | +0.006 [-0.002, +0.014] | **-0.076 [-0.094, -0.058]** | +0.000 [-0.005, +0.005] | **-0.463 [-0.487, -0.439]** | +0.006 [-0.001, +0.013] | **+0.045 [+0.035, +0.056]** |
| 2 | 0 | -0.006 [-0.013, +0.002] | -0.001 [-0.007, +0.004] | -0.006 [-0.013, +0.002] | -0.001 [-0.007, +0.004] | **-0.155 [-0.172, -0.137]** | +0.000 [-0.001, +0.001] | **+0.055 [+0.044, +0.066]** |
| 1 | 0 | -0.006 [-0.012, +0.001] | -0.001 [-0.005, +0.004] | -0.007 [-0.015, +0.000] | -0.002 [-0.007, +0.003] | **-0.150 [-0.167, -0.133]** | +0.002 [-0.001, +0.005] | **+0.059 [+0.048, +0.071]** |
| 0.5 | 0 | -0.006 [-0.013, +0.001] | -0.003 [-0.007, +0.001] | -0.005 [-0.013, +0.002] | -0.002 [-0.007, +0.002] | **-0.149 [-0.169, -0.130]** | -0.000 [-0.002, +0.002] | **+0.064 [+0.052, +0.075]** |

Strict Pd / RMSE (deg) per method:

| severity | SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|---|
| 2 | 15 | 0.924 / 0.223 | 0.926 / 0.230 | 0.914 / 0.233 | 0.917 / 0.234 | 0.449 / 0.581 | 0.934 / 0.223 |
| 1 | 15 | 0.909 / 0.229 | 0.909 / 0.228 | 0.910 / 0.237 | 0.911 / 0.236 | 0.468 / 0.590 | 0.926 / 0.229 |
| 0.5 | 15 | 0.862 / 0.243 | 0.867 / 0.236 | 0.791 / 0.258 | 0.867 / 0.238 | 0.399 / 0.562 | 0.906 / 0.256 |
| 2 | 0 | 0.688 / 0.420 | 0.688 / 0.420 | 0.682 / 0.422 | 0.687 / 0.423 | 0.533 / 0.536 | 0.743 / 0.408 |
| 1 | 0 | 0.681 / 0.426 | 0.682 / 0.426 | 0.675 / 0.424 | 0.680 / 0.424 | 0.531 / 0.535 | 0.740 / 0.413 |
| 0.5 | 0 | 0.663 / 0.433 | 0.663 / 0.433 | 0.657 / 0.431 | 0.660 / 0.433 | 0.514 / 0.536 | 0.727 / 0.421 |

## Impairment-free reference banks (seeds 5000 / 5015)

| SNR | NOMP | NOMP+selfcal | IABR-Net heat | IABR-v2 dual | network only | oracle-seeded |
|---|---|---|---|---|---|---|
| 15 | 0.929 [0.917, 0.940] | 0.931 [0.919, 0.942] | 0.918 [0.905, 0.932] | 0.925 [0.913, 0.936] | 0.448 [0.429, 0.466] | 0.938 [0.928, 0.948] |
| 0 | 0.690 [0.670, 0.709] | 0.690 [0.670, 0.709] | 0.685 [0.664, 0.705] | 0.690 [0.669, 0.709] | 0.535 [0.515, 0.555] | 0.744 [0.726, 0.761] |

## M7: unknown number of paths (L ~ U{1..8})

Test banks 1000 scenes per SNR (seeds 6000 / 6015); constants chosen on separate tuning banks (500 per SNR, seeds 6100 / 6115). CFAR (a): tau = -sigma^2 ln(1 - (1 - Pfa)^(1/256)) = 10.145 sigma^2 (Pfa = 1e-2, Mamandipoor et al. 2016 with N = 256 measurements); the test statistic is the max over the 4x-oversampled FFT grid, on which this tau gives a realised noise-only false-alarm rate of about 0.07 (check_sim.log), so (a') uses the Monte-Carlo kappa = 12.320 that gives exactly 1e-2 on that grid. Blind rules: MDL (256 ln E_k + 2k ln 512), AIC (256 ln E_k + 4k), blind CFAR (sigma_hat^2 = E_10/(256-20), kappa_b = 13.0 tuned); primary blind rule chosen on the tuning banks: **blind CFAR kappa_b***. IABR-Net: count of heatmap local maxima above t = 0.45 (tuned), then heat-seeded decode with that count. Tuning-bank mean P(L_hat = L): heat count t* 0.672, blind CFAR kappa_b* 0.688, MDL 0.681, AIC 0.000, (a) CFAR oracle 0.674, (a') CFAR oracle MC 0.678.

### SNR 15 dB (true L histogram 1..8: [131, 119, 129, 113, 130, 114, 133, 131])

| method | P(L_hat = L) [95% CI] | path recall [95% CI] | precision [95% CI] | RMSE matched (deg) | mean(L_hat - L) |
|---|---|---|---|---|---|
| NOMP CFAR (a) oracle sigma2 | 0.890 [0.871, 0.909] | 0.851 [0.840, 0.862] | 0.844 [0.833, 0.855] | 0.240 | +0.038 |
| NOMP CFAR (a') oracle sigma2, MC kappa | 0.941 [0.926, 0.955] | 0.851 [0.839, 0.862] | 0.857 [0.846, 0.868] | 0.241 | -0.035 |
| NOMP blind MDL | 0.922 [0.905, 0.938] | 0.851 [0.840, 0.862] | 0.851 [0.839, 0.862] | 0.241 | +0.002 |
| NOMP blind AIC | 0.000 [0.000, 0.000] | 0.849 [0.838, 0.859] | 0.384 [0.372, 0.397] | 0.242 | +5.479 |
| NOMP blind CFAR (kappa_b tuned) | 0.933 [0.917, 0.948] | 0.850 [0.839, 0.862] | 0.854 [0.843, 0.865] | 0.241 | -0.020 |
| IABR-Net heat count | 0.868 [0.848, 0.888] | 0.830 [0.818, 0.842] | 0.854 [0.844, 0.865] | 0.242 | -0.128 |
| NOMP @ heat count | 0.868 [0.848, 0.888] | 0.841 [0.829, 0.853] | 0.865 [0.855, 0.876] | 0.239 | -0.128 |
| NOMP known L | 1.000 [1.000, 1.000] | 0.852 [0.841, 0.863] | 0.852 [0.841, 0.863] | 0.241 | +0.000 |
| IABR-Net heat known L | 1.000 [1.000, 1.000] | 0.832 [0.820, 0.844] | 0.832 [0.820, 0.844] | 0.244 | +0.000 |

P(L_hat = L) by true L:

| method | L=1 | L=2 | L=3 | L=4 | L=5 | L=6 | L=7 | L=8 |
|---|---|---|---|---|---|---|---|---|
| NOMP CFAR (a) oracle sigma2 | 0.97 | 0.90 | 0.94 | 0.90 | 0.88 | 0.89 | 0.86 | 0.79 |
| NOMP CFAR (a') oracle sigma2, MC kappa | 0.99 | 0.97 | 0.98 | 0.94 | 0.93 | 0.91 | 0.90 | 0.89 |
| NOMP blind MDL | 0.99 | 0.98 | 0.96 | 0.94 | 0.89 | 0.89 | 0.87 | 0.85 |
| NOMP blind AIC | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| NOMP blind CFAR (kappa_b tuned) | 0.98 | 0.97 | 0.97 | 0.94 | 0.92 | 0.91 | 0.90 | 0.88 |
| IABR-Net heat count | 1.00 | 0.99 | 0.96 | 0.88 | 0.82 | 0.77 | 0.80 | 0.71 |
| NOMP @ heat count | 1.00 | 0.99 | 0.96 | 0.88 | 0.82 | 0.77 | 0.80 | 0.71 |
| NOMP known L | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| IABR-Net heat known L | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Paired differences [95% CI]:

| difference | P(L_hat = L) | recall | precision |
|---|---|---|---|
| IABR-Net heat count - NOMP CFAR (a) oracle sigma2 | -0.022 [-0.044, +0.001] | **-0.021 [-0.028, -0.015]** | **+0.010 [+0.003, +0.017]** |
| IABR-Net heat count - NOMP blind CFAR (kappa_b tuned) | **-0.065 [-0.083, -0.047]** | **-0.021 [-0.027, -0.014]** | -0.000 [-0.007, +0.007] |
| IABR-Net heat count - NOMP CFAR (a') oracle sigma2, MC kappa | **-0.073 [-0.090, -0.055]** | **-0.021 [-0.027, -0.014]** | -0.003 [-0.010, +0.004] |
| NOMP @ heat count - NOMP CFAR (a) oracle sigma2 | -0.022 [-0.044, +0.001] | **-0.010 [-0.014, -0.007]** | **+0.021 [+0.016, +0.026]** |
| NOMP @ heat count - NOMP blind CFAR (kappa_b tuned) | **-0.065 [-0.083, -0.047]** | **-0.010 [-0.013, -0.006]** | **+0.011 [+0.007, +0.016]** |
| NOMP CFAR (a) oracle sigma2 - NOMP blind CFAR (kappa_b tuned) | **-0.043 [-0.058, -0.029]** | +0.001 [+0.000, +0.002] | **-0.010 [-0.013, -0.008]** |
| IABR-Net heat known L - NOMP known L | +0.000 [+0.000, +0.000] | **-0.020 [-0.026, -0.013]** | **-0.020 [-0.026, -0.013]** |

### SNR 0 dB (true L histogram 1..8: [138, 125, 119, 118, 121, 120, 134, 125])

| method | P(L_hat = L) [95% CI] | path recall [95% CI] | precision [95% CI] | RMSE matched (deg) | mean(L_hat - L) |
|---|---|---|---|---|---|
| NOMP CFAR (a) oracle sigma2 | 0.491 [0.460, 0.522] | 0.435 [0.421, 0.451] | 0.529 [0.513, 0.544] | 0.440 | -0.789 |
| NOMP CFAR (a') oracle sigma2, MC kappa | 0.442 [0.411, 0.471] | 0.427 [0.412, 0.442] | 0.558 [0.542, 0.575] | 0.440 | -1.051 |
| NOMP blind MDL | 0.463 [0.433, 0.493] | 0.428 [0.413, 0.443] | 0.553 [0.536, 0.569] | 0.440 | -1.011 |
| NOMP blind AIC | 0.000 [0.000, 0.000] | 0.433 [0.418, 0.448] | 0.194 [0.186, 0.202] | 0.449 | +5.520 |
| NOMP blind CFAR (kappa_b tuned) | 0.457 [0.427, 0.488] | 0.429 [0.414, 0.443] | 0.552 [0.536, 0.568] | 0.440 | -1.000 |
| IABR-Net heat count | 0.476 [0.445, 0.507] | 0.433 [0.418, 0.448] | 0.519 [0.502, 0.535] | 0.441 | -0.735 |
| NOMP @ heat count | 0.476 [0.445, 0.507] | 0.436 [0.421, 0.450] | 0.521 [0.505, 0.537] | 0.442 | -0.735 |
| NOMP known L | 1.000 [1.000, 1.000] | 0.444 [0.429, 0.458] | 0.444 [0.429, 0.458] | 0.443 | +0.000 |
| IABR-Net heat known L | 1.000 [1.000, 1.000] | 0.440 [0.425, 0.455] | 0.440 [0.425, 0.455] | 0.444 | +0.000 |

P(L_hat = L) by true L:

| method | L=1 | L=2 | L=3 | L=4 | L=5 | L=6 | L=7 | L=8 |
|---|---|---|---|---|---|---|---|---|
| NOMP CFAR (a) oracle sigma2 | 0.90 | 0.84 | 0.69 | 0.56 | 0.36 | 0.33 | 0.16 | 0.07 |
| NOMP CFAR (a') oracle sigma2, MC kappa | 0.93 | 0.85 | 0.67 | 0.42 | 0.26 | 0.21 | 0.12 | 0.04 |
| NOMP blind MDL | 0.93 | 0.85 | 0.69 | 0.47 | 0.30 | 0.26 | 0.14 | 0.05 |
| NOMP blind AIC | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| NOMP blind CFAR (kappa_b tuned) | 0.93 | 0.85 | 0.69 | 0.47 | 0.29 | 0.24 | 0.12 | 0.04 |
| IABR-Net heat count | 0.93 | 0.82 | 0.62 | 0.47 | 0.35 | 0.32 | 0.17 | 0.10 |
| NOMP @ heat count | 0.93 | 0.82 | 0.62 | 0.47 | 0.35 | 0.32 | 0.17 | 0.10 |
| NOMP known L | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| IABR-Net heat known L | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Paired differences [95% CI]:

| difference | P(L_hat = L) | recall | precision |
|---|---|---|---|
| IABR-Net heat count - NOMP CFAR (a) oracle sigma2 | -0.015 [-0.035, +0.004] | -0.002 [-0.007, +0.003] | **-0.010 [-0.017, -0.003]** |
| IABR-Net heat count - NOMP blind CFAR (kappa_b tuned) | +0.019 [-0.001, +0.040] | +0.005 [-0.000, +0.010] | **-0.033 [-0.041, -0.026]** |
| IABR-Net heat count - NOMP CFAR (a') oracle sigma2, MC kappa | **+0.034 [+0.013, +0.055]** | **+0.006 [+0.001, +0.012]** | **-0.040 [-0.047, -0.032]** |
| NOMP @ heat count - NOMP CFAR (a) oracle sigma2 | -0.015 [-0.035, +0.004] | +0.000 [-0.002, +0.003] | **-0.007 [-0.013, -0.001]** |
| NOMP @ heat count - NOMP blind CFAR (kappa_b tuned) | +0.019 [-0.001, +0.040] | **+0.007 [+0.004, +0.011]** | **-0.031 [-0.037, -0.025]** |
| NOMP CFAR (a) oracle sigma2 - NOMP blind CFAR (kappa_b tuned) | **+0.034 [+0.018, +0.051]** | **+0.007 [+0.004, +0.010]** | **-0.023 [-0.029, -0.019]** |
| IABR-Net heat known L - NOMP known L | +0.000 [+0.000, +0.000] | -0.004 [-0.009, +0.001] | -0.004 [-0.009, +0.001] |

## Summary

### Severity at which NOMP loses more than 0.05 paper-style Pd vs its clean bank

| impairment | SNR | first severity with loss > 0.05 | loss there [95% CI] | worst severity: loss |
|---|---|---|---|---|
| M1 | 15 | 0.3 | -0.062 [-0.074, -0.051] | 0.3: -0.062 [-0.074, -0.051] |
| M1 | 0 | none (up to the largest tested) | - | 0.3: -0.024 [-0.041, -0.008] |
| M2 | 15 | 0.05 | -0.058 [-0.069, -0.047] | 0.2: -0.302 [-0.322, -0.283] |
| M2 | 0 | 0.1 | -0.065 [-0.078, -0.052] | 0.2: -0.171 [-0.189, -0.153] |
| M3 | 15 | ph20_g0 | -0.101 [-0.115, -0.087] | ph45_g0: -0.324 [-0.345, -0.303] |
| M3 | 0 | ph30_g0 | -0.101 [-0.117, -0.084] | ph45_g0: -0.207 [-0.226, -0.189] |
| M4 | 15 | 2 | -0.174 [-0.190, -0.159] | 1: -0.634 [-0.650, -0.616] |
| M4 | 0 | 2 | -0.115 [-0.130, -0.101] | 1: -0.499 [-0.520, -0.477] |
| M5 | 15 | 4 | -0.156 [-0.171, -0.141] | 1: -0.750 [-0.766, -0.733] |
| M5 | 0 | 3 | -0.102 [-0.118, -0.085] | 1: -0.521 [-0.543, -0.498] |
| M5c | 15 | 4 | -0.454 [-0.473, -0.434] | 1: -0.750 [-0.766, -0.733] |
| M5c | 0 | 4 | -0.245 [-0.264, -0.226] | 1: -0.521 [-0.543, -0.498] |
| M6 | 15 | 20 | -0.079 [-0.093, -0.066] | 30: -0.172 [-0.189, -0.155] |
| M6 | 0 | 30 | -0.109 [-0.126, -0.094] | 30: -0.109 [-0.126, -0.094] |
| M8 | 15 | 0.5 | -0.067 [-0.081, -0.055] | 0.5: -0.067 [-0.081, -0.055] |
| M8 | 0 | none (up to the largest tested) | - | 0.5: -0.027 [-0.037, -0.016] |

### Cells where an NN-containing method is significantly better than BOTH NOMP and NOMP+selfcal (paper-style Pd, CIs exclude 0)

| impairment | severity | SNR | method | Pd | NOMP Pd | NOMP+selfcal Pd | - NOMP [CI] | - NOMP+selfcal [CI] |
|---|---|---|---|---|---|---|---|---|
| M3 | ph0_g6 | 15 | IABR-Net heat | 0.884 | 0.813 | 0.815 | +0.071 [+0.057, +0.085] | +0.069 [+0.055, +0.084] |
| M3 | ph0_g6 | 15 | IABR-v2 dual | 0.877 | 0.813 | 0.815 | +0.064 [+0.050, +0.077] | +0.062 [+0.048, +0.075] |
| M3 | ph30_g4 | 15 | IABR-Net heat | 0.722 | 0.701 | 0.701 | +0.020 [+0.006, +0.034] | +0.021 [+0.007, +0.034] |
| M3 | ph30_g4 | 15 | IABR-v2 dual | 0.726 | 0.701 | 0.701 | +0.024 [+0.014, +0.035] | +0.025 [+0.015, +0.036] |
| M3 | ph30_g4 | 0 | IABR-v2 dual | 0.590 | 0.580 | 0.581 | +0.009 [+0.001, +0.017] | +0.009 [+0.001, +0.017] |
| M4 | 2 | 15 | IABR-v2 dual | 0.769 | 0.755 | 0.757 | +0.015 [+0.006, +0.023] | +0.012 [+0.004, +0.020] |
| M4 | 2 | 0 | IABR-v2 dual | 0.580 | 0.574 | 0.574 | +0.006 [+0.001, +0.010] | +0.006 [+0.001, +0.010] |

Cells where an NN method beats NOMP but NOT NOMP+selfcal: M1 0.3 SNR 15 IABR-Net heat (vs NOMP +0.017 [+0.007, +0.028], vs selfcal +0.007 [-0.002, +0.016]); M1 0.3 SNR 15 IABR-v2 dual (vs NOMP +0.013 [+0.005, +0.023], vs selfcal +0.003 [-0.003, +0.011]); M3 ph20_g0 SNR 15 IABR-Net heat (vs NOMP +0.016 [+0.007, +0.026], vs selfcal +0.002 [-0.005, +0.009]); M3 ph20_g0 SNR 15 IABR-v2 dual (vs NOMP +0.014 [+0.006, +0.022], vs selfcal -0.001 [-0.004, +0.002]); M3 ph30_g0 SNR 15 IABR-Net heat (vs NOMP +0.013 [+0.002, +0.024], vs selfcal +0.004 [-0.006, +0.014]); M3 ph30_g0 SNR 15 IABR-v2 dual (vs NOMP +0.009 [+0.003, +0.016], vs selfcal +0.000 [-0.005, +0.005]).


### Oracle-seeded headroom at the severity with the largest gap (paper-style Pd)

The oracle-seeded decoder starts the same Newton + cyclic refinement at the true angles; a large gap over NOMP is an UPPER bound on what a better initialiser alone could recover (part of it may be a worse objective at the truth, as found on the official bank in the verify stage).

| impairment | severity | NOMP | oracle-seeded | gap (oracle - NOMP) [CI] |
|---|---|---|---|---|
| M1 | 0.3 (SNR 15) | 0.867 | 0.889 | +0.023 [+0.015, +0.031] |
| M1 | 0.3 (SNR 0) | 0.666 | 0.737 | +0.071 [+0.058, +0.084] |
| M2 | 0.2 (SNR 15) | 0.627 | 0.689 | +0.062 [+0.051, +0.073] |
| M2 | 0.2 (SNR 0) | 0.518 | 0.622 | +0.103 [+0.088, +0.119] |
| M3 | ph45_g0 (SNR 15) | 0.605 | 0.661 | +0.056 [+0.045, +0.067] |
| M3 | ph45_g0 (SNR 0) | 0.483 | 0.595 | +0.112 [+0.097, +0.128] |
| M4 | 1 (SNR 15) | 0.295 | 0.558 | +0.263 [+0.244, +0.281] |
| M4 | 1 (SNR 0) | 0.191 | 0.528 | +0.337 [+0.317, +0.358] |
| M5 | 1 (SNR 15) | 0.179 | 0.575 | +0.396 [+0.369, +0.420] |
| M5 | 1 (SNR 0) | 0.169 | 0.512 | +0.343 [+0.321, +0.365] |
| M5c | 1 (SNR 15) | 0.179 | 0.575 | +0.396 [+0.369, +0.420] |
| M5c | 1 (SNR 0) | 0.169 | 0.512 | +0.343 [+0.321, +0.365] |
| M6 | 30 (SNR 15) | 0.757 | 0.830 | +0.073 [+0.060, +0.086] |
| M6 | 30 (SNR 0) | 0.580 | 0.676 | +0.095 [+0.081, +0.109] |
| M8 | 0.5 (SNR 15) | 0.862 | 0.906 | +0.045 [+0.035, +0.056] |
| M8 | 0.5 (SNR 0) | 0.663 | 0.727 | +0.064 [+0.052, +0.075] |
| clean | - (SNR 15) | 0.929 | 0.938 | +0.009 [+0.004, +0.015] |
| clean | - (SNR 0) | 0.690 | 0.744 | +0.054 [+0.043, +0.066] |



---

## SOURCE FILE: iabc_v2/adversarial/VERDICT.md
(original path: paper/evidence/deep_research/iabc_v2/adversarial/VERDICT.md)

# Adversarial verdict: IABC-v2 claims and the keep / replace / drop decision

Folder: `D:/ai_ml_project/paper/evidence/deep_research/iabc_v2/adversarial/`. Every number below comes from a script in this folder, with its stdout in the `.log` next to it.

## Seeds

All seeds are fresh and disjoint from every earlier training, validation, tuning and test seed:

| Seeds | Script | Use |
|---|---|---|
| 9300-9307 (+[s,1], [s,3]) | `a3_test.py` | test cells |
| 9330-9332 | `a1_crb_check.py` | CRB check |
| 9340-9347 | `a0_proto.py` | prototype; timing and sanity only |
| 9350-9352 | `a2_unit.py` | unit checks |
| 9360-9370 | `a6_d1_check.py` | old-IABC diagnosis check |

The official bank is the fixed 8000-scene bank (`net__official.npz` Ht, true L). The plan file `a3_plan.json` was written by `a3_test.py` at 10:25:13, before its first test computation. It first landed in `../../iabc/` because `icommon.HERE` overwrote the script's own folder path; I moved it here and fixed the path in the script.

Large outputs are in `C:/Users/Milon/AppData/Local/Temp/claude/D--thesis/a5db9a29-d75e-4561-834b-cd0638a16d91/scratchpad/dr_cache/iabc_v2_adv/` (cell__*.npz, bank__official.npz, bank chunk .pkl files, 10 MB). They are temporary and can be regenerated with `a3_test.py`, which takes about 25 min.

Statistics: paired bootstrap, 2000 resamples within SNR groups, seed 0. `*` means the 95% CI excludes 0.

## 1. Code audit

**Seed disjointness: CONFIRMED** (`a2_unit.log`).
- Training and validation streams: v2a `[62000000,k]`, val `62999999`; v2b data `[63000000,k]`, val `[63999999,k]`; shuffling `[64000000,step]`. Test streams: `8900+k`, `[8900+k,1]`, `[8900+k,3]`.
- numpy aliases `default_rng(s)` with `default_rng([s,0])`. I verified this is true. After normalising the aliasing, the training/validation and test seed keys still have no element in common.
- No identical first-draw streams were found.
- Model selection used only the validation seeds: `train_v2a.py` selects on 62999999 and `train_v2b.py` on the 63999999 chunks.
- Timeline: v2b training ended 08:59, `e1_eval` started 09:01, `criteria.json` was written 06:30.
- One remark: `criteria.json`'s approximate bounds were computed on the test-seed angles (`d2_crb.py`). That is not model selection.

**Identifiable projection is the same for target and estimate: CONFIRMED.** `to_ident` (torch) and `ident_vec` / `S.project_impairment` differ by at most 2.6e-7 (float32), and the projection is idempotent.

**Correction sign and conjugation: CONFIRMED.**
- Noiseless 30 deg / 6 dB: apply_corr(true target) leaves 1.7e-6 deg of non-identifiable-free phase and 2.8e-7 dB of gain.
- Flipping the Tx or Rx phase sign instead leaves 77 / 84 deg.
- Trained models (20 deg / 4 dB, 25 dB): v2b leaves 0.99 deg as used, against 15.1 deg with either sign flipped.

**CRB derivation: CONFIRMED** (`a1_crb_check.log`).
- An independent model (angle parametrisation, simulator steering vectors, finite-difference Jacobian) gives CRB / `d2_crb` CRB ratios of 1.000000 (min and max) for phase and gain, with known and unknown angles. The impairment-block Jacobian differs by 6e-9.
- Monte-Carlo efficient-estimator check (300 scenes, 30 deg / 6 dB, Levenberg-Marquardt ML) gives MSE/CRB of:

  | SNR (dB) | Phase MSE / CRB | Gain MSE / CRB |
  |---|---|---|
  | 15 | 1.017 | 0.982 |
  | 25 | 0.992 | 0.991 |
  | 35 | 1.020 | 0.985 |

  All CIs contain 1, so the bound is attained.
- Noise variance of to_ant(noise) is 0.19956 against 10^-0.7 = 0.19953.
- "Knowing the angles barely changes it": at 0 dB the bound is 11.96 deg with unknown angles and 11.57 deg with known angles.

**Fair classical comparators: REFUTED (the comparison set was too weak).**
- The "tuned self-cal" comparator (lam 1, tau 2) gates itself off at large impairments, because model mismatch lowers its own SNR estimate. Its removal at SNR >= 5 dB is only 22% at 30/6 and 42% at 45 deg (my run), while the same ALS with the gate open removes 88% and 96%.
- The Toeplitz estimator is a strawman when there are several paths.
- The column labelled "Oracle (true angles)" is a 4-iteration, unshrunk ALS. Against the known-angle CRB its MSE is 2.2x at 25 dB and 13x at 35 dB (`a1`), so it is not an oracle bound.
- The strong classical estimator that was missing is joint ML plus shrinkage. It is added in section 3.

## 2. Re-measured headline numbers (fresh seeds 9300-9307, 200 scenes x 8 SNR, L=3)

**% identifiable MSE removed at SNR >= 5 dB** (`a5_summary.log` section 1; RMS % in parentheses):

| Cell | Claimed v2b | Replicated v2b | Tuned SC | Gate-open SC | EB-ML (classical) |
|---|---|---|---|---|---|
| 8 deg phase | 68 | 67.4 [66.3,68.5] (43) | 47.5 | 18.1 | 59.4 [49.5,65.9] |
| 3 dB gain | 90 | 90.3 [89.7,91.0] (69) | 85.0 | 86.4 | 88.8 [87.3,90.0] |
| 20 deg phase | 91 | 90.6 (69) | 84.0 | 86.6 | 89.2 |
| 6 dB gain | 96.5 | 96.5 (81) | 78.9 | 95.0 | 96.0 |
| 30 deg / 6 dB | 93 / 96 | 92.9 / 96.2 (73 / 81) | 21.9 / 22.2 | 87.7 / 93.8 | 92.5 / 95.6 |
| 45 deg phase | 97 | 97.2 (83) | 42.5 | 95.6 | 95.4 |
| 8 deg / 3 dB | - | 68.2 / 90.2 | 47.6 / 84.6 | - | 58.8 / 88.9 |

**Residual RMS per SNR** (`a5_summary.log` section 2) matches the claims:
- 8 deg at -5 dB: v2b 4.93 deg against 4.28 deg uncorrected (claim: 5.1 vs 4.3).
- 30/6 at 25 dB: v2b 1.60 deg / 0.24 dB.
- v2b on ideal hardware, official bank: 1.54 deg / 0.21 dB added (claim: 1.6 / 0.21).

**Downstream paper Pd, v2b + NOMP + tuned SC minus NOMP + tuned SC** (claimed value in parentheses):

| Cell | Difference |
|---|---|
| clean | -0.000 [-0.002, +0.002] (claimed -0.002) |
| 8 deg | +0.001 (ns) |
| 3 dB | +0.002 (ns) |
| 8 / 3 | +0.003 [-0.002, +0.007] (claimed +0.004*, **now ns**) |
| 20 deg | +0.006* (+0.004*) |
| 6 dB | +0.008* (+0.010*) |
| 30 / 6 | +0.049 [0.041, 0.058]* (+0.049*) |
| 45 deg | +0.057 [0.049, 0.064]* (+0.057*) |

v2b + NOMP minus NOMP: 45 deg +0.067*, 30/6 +0.057*, 6 dB +0.031*, 20 deg +0.014*, 3 dB +0.012*, 8 deg +0.003*. Strict Pd gives the same differences.

**Official bank (deterministic; reproduced exactly):**

| Pipeline | Pd | Difference vs NOMP |
|---|---|---|
| NOMP | 0.7581 | - |
| v2b + NOMP | 0.7576 | -0.001 [-0.002, +0.001] |
| v2b + NOMP + SC tuned | 0.7559 | -0.002 [-0.004, -0.001]* |
| NOMP + SC tuned | 0.7565 | -0.002 [-0.003, -0.000]* |

v2b + NOMP + SC tuned minus NOMP + SC tuned is -0.001 [-0.002, +0.000].

## 3. Does a simple classical change close the gap? (constants fixed before the test run)

**Comparators:**
- **More ALS iterations** (tuned SC, 10 iterations): no effect anywhere (|diff| <= 0.001). It does not close the gap.
- **Re-detection** (2 rounds of NOMP on the corrected channel, then tuned SC): +0.004 to +0.017* over tuned SC. It closes only a small part.
- **EB-ML** (`a_classical.py`), fully classical with no learning:
  1. NOMP, then gate-open ALS.
  2. Joint Levenberg-Marquardt ML over all parameters.
  3. Positive-part James-Stein shrinkage per block, using the estimate's own CRB.
  4. Re-detect; 2 rounds.
- **EB-ML-g5 / g10:** EB-ML applied only where its own blind SNR estimate is >= 5 / 10 dB.
  - The blind estimate tracks the nominal SNR: median 4.2 dB at 5 dB nominal, 24.5 dB at 25 dB nominal.
  - The prototype on seeds 9340-9347 showed ungated EB-ML is harmful on clean scenes at <= 0 dB. The 5 dB gate was fixed from that, before testing; 10 dB is the earlier snrgate threshold.

**Paper Pd differences (`a5_summary.log` section 4):**

| Cell | EB-ML-g5+NOMP − NOMP+SC tuned | v2b+NOMP+SC tuned − EB-ML-g5+NOMP+SC tuned | v2b+NOMP − EB-ML-g5+NOMP |
|---|---|---|---|
| clean | +0.001 | +0.000 | +0.000 |
| 8 deg | +0.003* | +0.000 | +0.000 |
| 3 dB | +0.009* | **-0.005*** | **-0.006*** |
| 8 / 3 | +0.009* | **-0.006*** | **-0.007*** |
| 20 deg | +0.003* | +0.001 | +0.002 |
| 6 dB | +0.024* | **-0.014*** | **-0.016*** |
| 30 / 6 | +0.059* | **-0.009*** | **-0.009*** |
| 45 deg | +0.036* | **+0.021*** | **+0.021*** |

- Official bank: EB-ML-g5 + NOMP minus NOMP is -0.000 [-0.001, +0.000]; EB-ML-g10 + NOMP is -0.000. **No loss on ideal hardware.**
- Ungated EB-ML loses: -0.015* on the official bank, -0.008* on the clean cell.

**Conclusion.** A classical joint-ML + shrinkage corrector with a blind 5 dB gate:
- beats NOMP + tuned SC in all 7 impaired cells;
- has no loss on the official bank;
- is significantly **better** than the full v2b pipeline in 4 of 7 impaired cells (3 dB, 8/3, 6 dB, 30/6);
- is not significantly different in 2 cells (8 deg, 20 deg);
- is worse only at 45 deg phase (-0.021).

At 45 deg the gate is the weak point: its blind SNR is under-estimated at 5 dB under large mismatch. Ungated EB-ML + NOMP scores 0.564 against v2b + NOMP's 0.572 there (point estimates only). On error removal, EB-ML is within 0.4-1.5 MSE-points of v2b at >= 20 deg / >= 3 dB, and 8 points behind at 8 deg.

Costs:
- EB-ML takes about 37 ms/scene, against about 6.5 ms for the v2b estimate (`a0_proto.log`). v2b is about 6x faster.
- EB-ML-g5's gate was chosen on prototype data, not on test data.

**Perfect correction is not an upper bound** (the claim says this for gain). Confirmed and stronger: EB-ML-g5 + NOMP beats CEILING in 3 dB (0.751 vs 0.741), 6 dB (0.744 vs 0.704) and 30/6 (0.640 vs 0.622).

## 4. Verdict per claim

1. **Old IABC diagnosis** (`d1`; fresh seeds 9360-9370, `a6_d1_check.log`): **CONFIRMED, two wording fixes needed.**
   - Replicated: phase removed 43.9 / 24.4 / 7.7% with slope 0.25 / 0.15 / 0.05 for L = 1 / 3 / 9 at 25 dB; the phase feature removes 83.7% for L=1 and adds 650-2900% error for L >= 3; outside the training range the slope is 0.03 at 20 deg and 0.01 at 45 deg; gain removal by the IABC output is 95.0 -> 62.6%.
   - Fix 1: "95% -> 63%" is the IABC output, not "the gain input" (the raw gain feature gives 98.5 -> 55.5%).
   - Fix 2: the phase feature also fails for L=1 at low SNR (original log: -4302% at 0 dB). Say "exact only for one path at high SNR".
2. **CRB values, CRB efficiency, "angles barely matter": CONFIRMED.** One wording fix: "for 8 deg / 3 dB at SNR <= 5 dB the bound exceeds the error" is true for phase (7.1 deg > 4.3 deg) but not for gain at 5 dB (1.13 dB < 1.68 dB). For gain it holds only at <= 0 dB.
3. **"Perfect correction" Pd table and "the unremovable ramp causes most of the loss": CONFIRMED.** CEILING on fresh seeds: 45 deg 0.596, 8 deg 0.739. "Not an upper bound for gain" is CONFIRMED and holds for 30/6 too.
4. **"v2b removes 90-97% of the impairment, close to the bound": NEEDS REWORDING.**
   - The numbers replicate: 90.3-97.2% MSE at SNR >= 5 dB for >= 20 deg / >= 3 dB, and 67-68% at 8 deg.
   - But they are **MSE** percentages. In RMS terms they are 69-83%, and 43-44% at 8 deg.
   - The comparison with "tuned self-cal" and the "oracle" overstates the network's edge. A classical joint-ML + shrinkage estimator removes 88.8-96.0% in the same cells, and 59% at 8 deg.
5. **"Gains up to +0.057 Pd over tuned self-cal at 45 deg and 30/6": CONFIRMED numerically (+0.057*, +0.049*). Misleading as evidence for a network:**
   - the reference is a self-gated comparator that switches itself off at large impairments;
   - against EB-ML-g5 the v2b pipeline is +0.021* at 45 deg and **-0.009*** at 30/6;
   - "7 of 10 cells significant" shrinks on fresh seeds: 8/3 is no longer significant (+0.003 [-0.002, 0.007]); 4 of 7 tested cells are significant (5 deg and 30 deg were not re-run).
6. **Official bank:**
   - "v2b+NOMP -0.001 neutral; full pipeline -0.002*, mostly from the SC stage": **CONFIRMED** (identical numbers; NOMP+SC tuned alone is -0.002*).
   - "Old IABC -0.008*": not re-run here; taken from the cached `e1_eval`.
7. **Closely spaced paths (-0.105* at 3 deg), 30-35 dB banks, IABR-Net swap (+0.074*, +0.041*), latency 5.8 vs 1.6 ms: NOT RE-RUN** (taken from `e1_eval` / `t3_latency` logs; unverified here). No contradicting evidence. My prototype timing of the v2b estimate (6.5 ms/scene at batch 40) is consistent.
8. **Decision rule** (i pass, ii pass, iii fail by 0.002): **CONFIRMED as applied.**
   - (iii) reproduces exactly.
   - (ii) on fresh seeds: 4 significant of the 7 tested cells, none negative. ph30 was significant in the original and is very likely significant again, so (ii) still passes by about one cell.
   - "v2b+NOMP without SC would pass (iii)": CONFIRMED (-0.001 [-0.002, +0.001]). The author rightly does not count it.
9. **"Drop the 'network is needed' claim": CONFIRMED, and strengthened.**
   - It is not needed on ideal hardware.
   - On impaired hardware a classical EB-ML corrector matches or beats it in 6 of 7 cells.
10. **"Replace the old IABC with v2b as an optional module for impaired hardware": NEEDS REWORDING.**
    - v2b is clearly better than the old IABC.
    - But it is presented without the strongest classical alternative: classical joint ML + shrinkage + gate is significantly better downstream at 3 dB, 8/3, 6 dB and 30/6, and equal at 8 and 20 deg.
    - v2b keeps a significant advantage only for very large phase errors (45 deg: +0.021*) and in speed (about 6x faster).
    - Defensible wording: "a learned corrector (v2b) is a fast alternative to a classical ML/shrinkage self-calibration; neither is needed on ideal hardware; the learned one is better only for >= 45 deg phase errors."

## Files
- `a0_proto.py/.log` (prototype)
- `a1_crb_check.py/.log` (CRB)
- `a2_unit.py/.log` (seeds, projection, sign)
- `a3_test.py/.log`, `a3_plan.json` (fresh-seed test and official bank)
- `a5_summary.py/.log`, `a5_results.json` (tables and CIs)
- `a6_d1_check.py/.log` (old-IABC diagnosis)
- `a_classical.py`, `a_lib.py` (classical comparators)
- Attempt-1 crash log: `a1_crb_check_attempt1.*` (an SVD failure in an unguarded Gauss-Newton step; replaced by guarded LM)


---

## SOURCE FILE: nn_decoder/REPORT.md
(original path: paper/evidence/deep_research/nn_decoder/REPORT.md)

# All-neural IABR-Net at full scale (CNN heatmap peaks -> learned decoder), compared with published work

Folder: `paper/evidence/deep_research/nn_decoder/`. Every number below is read from a file written by a script in this folder (stdout in the `.log` next to it): `s0_inventory` (banks), `s1_reproduce` (reproduces `learned_decoder/results5.json` exactly), `s2_predict` (predictions), `s3_stats` (metrics, CIs, per-SNR, bank counts, figure), `s4_latency`, `s5_resnet` (optional ResNet port + validation), `s6_agreement` (scene-level agreement with the classical decoder), `s7_report` (this file). No existing file was modified; `final.pt` and `lurd.pt` were only read.

## Verdict

* **Official bank (N=8000, L=3, ideal hardware)**: all-neural IABR-Net (SC on) paper-style Pd 0.7508 [0.7468, 0.7545]; SC off 0.7457. It beats the published U-Net (0.7366; paired d +0.0142 [+0.0108, +0.0176], strict-Pd d +0.0568 [+0.0530, +0.0605]) and the published ResNet (validated port, 0.7103; d +0.0404 [+0.0369, +0.0439]), but it is **below NOMP-only** (0.7581; d -0.0073 [-0.0091, -0.0056]) and statistically identical to the same CNN with the classical heat-seeded decoder (0.7503; d +0.0005 [-0.0002, +0.0011]).
* The learned decoder reproduces the classical Newton/cyclic/self-calibration decoder rather than improving on it: on the official bank 85.5% of scenes agree with the classical decoder to < 0.1 deg in every angle (median max difference 0.029 deg), and only 36 vs 45 scenes are fully resolved by one and not the other.
* **Across banks** (paper-style Pd, 95% CI of the paired difference above / below / containing 0): L=3 test banks (28): vs U-Net (14, 0, 14), vs NOMP-only (1, 12, 15), vs classical-decoder IABR-Net (1, 0, 27); L!=3 test banks (23): vs U-Net (7, 2, 14), vs NOMP-only (0, 13, 10), vs classical decoder (1, 1, 21). The only bank where all-neural beats NOMP-only is gain_g4_snr15 (gain impairment 4 dB at 15 dB, outside the identifiable-impairment range NOMP handles; the gain comes from the CNN/IABC front end, as for the classical-decoder pipeline).
* Self-calibration matters for the learned decoder: SC off loses 0.005 Pd on the official bank and is below the classical decoder on 14/28 L=3 banks; SC on is never below it on L=3 test banks.
* **Latency (CPU, 1 thread, median)**: all-neural 101.4 ms per scene at batch 1 and 8.14 ms/scene at batch 256, vs NOMP 4.8 / 0.76 ms and the classical-decoder pipeline 12.3 / 3.88 ms. The learned decoder is the slowest component (about 50 small unrolled torch steps per call), so the all-neural pipeline is not a latency win either.
* Bottom line for a paper: the all-neural IABR-Net is a fair "fully learned" entry that clearly beats the two published deep-learning baselines on their own benchmark (U-Net +0.014, ResNet +0.040 paper-style Pd; much larger margins in strict Pd because both drop scenes), but a model-based NOMP with known L remains the strongest method on ideal hardware and must be listed as the reference.

## Pipeline and model facts

* **All-neural IABR-Net** = CNN `IABRv2(32,10,32)` from `final.pt` (191,702 parameters, including the 458-parameter IABC impairment head) on Y -> heat = sigmoid(heat logits) (32x32) and the IABC-corrected channel Hc -> top-L local maxima of the heatmap (notebook `heat_peaks`: 3x3 wrap-around maximum filter, grid cells, no sub-grid interpolation) as seeds -> learned decoder `StagedSC(RefinerV3(), pre=6, rounds=3, inner=2)` from `lurd.pt` (4,803 parameters). Total 196,505 parameters. No FFT/greedy search and no classical Newton step anywhere. Paths per scene = known L (as for every method here). Inputs are the cached CNN outputs `outputs/cache/net__<bank>.npz`; `s4_latency` confirms that a fresh CPU forward + decoder reproduces the cached-input predictions (256 scenes, max difference 0.000 deg).
* **What the learned decoder computes** (`learned_decoder/exp.py`, `exp3.py`, `exp5.py`). Atom a(u,v)[n,m] = exp(-j n u + j m v); for a residual r and a candidate (u,v) the analytic score is S = sum r e^{j n u - j m v}, f = |S|^2.
  * Learned part: one shared MLP `RefinerV3` (7 -> 64 -> 64 -> 2, ReLU; 4,802 weights) plus one scalar `lam` (self-calibration strength, learned value 1.0232). Output step (du, dv) = (pi/32) tanh(MLP(features)); the last layer is zero-initialised, so the step rule is learned from scratch.
  * Features fed to the MLP (all analytic, computed from r, u, v): the analytic gradient of f, (df/du)/f and (df/dv)/f; four probe second differences of the score surface, (f(u+d)+f(u-d)-2f)/f and (f(v+d)+f(v-d)-2f)/f for d = 0.02 and 0.08 rad; and the normalised coherence |S| / sqrt(256 ||r||^2). No Hessian and no Newton formula is given.
  * Fixed (not learned) structure around it: (i) 6 pre-steps refining every seed against the full Hc; (ii) 3 cyclic rounds over the L paths in which LS gains of all L atoms are re-solved (ridge 1e-6), the other paths' LS fits are subtracted (residual subtraction) and the MLP takes 2 steps on that path; (iii) with SC on, 2 self-calibration iterations: LS model of Hc from the current paths, SNR estimate gated at tau = 5 (hard gate at test time), 3 alternating rank-one LS fits of per-row/per-column complex distortions, projection onto the identifiable subspace (remove mean log-gain, mean phase, linear phase ramp), shrink by lam, apply to Hc, then 2 more cyclic rounds with the same MLP. The decoder therefore is an unrolled NOMP-style refinement whose step rule is learned; search (seed choice) is done by the CNN heatmap.
  * Training (earlier stage, `exp5.py`, not redone here): 1,500 steps, batch 64, seed 55, Adam 2e-3 cosine, deep-supervised permutation-matched angle loss, L = 3 only, CNN frozen, scenes from `iabr2_sim` with SNR -15..24 dB, phase <= 8 deg, gain <= 3 dB. Banks with L != 3 are therefore out of its training distribution and are reported separately.
* Reproduction check (`s1_reproduce.log`): the 2000-scene subsets of `results5.json` are reproduced exactly (official learned_no_sc 0.7437, learned_with_sc 0.7465; all diffs +0.0000), and the full-scale wrapper `ndcommon.learned_decode` gives bit-identical predictions to `exp.run_learned` on that subset.
* Other models: U-Net (Lloria et al., official weights, PyTorch port in `notebook_src.py`) 31,261,441 parameters (`outputs/logs/run_log.txt`); ResNet (Lloria et al., official weights, port in `s5_resnet.py`) 466,321 parameters; NOMP-only has none.

## Official bank (N=8000, L=3, 8 SNR groups x 1000; mean over SNR groups; 95% paired-bootstrap percentile CI, 2000 resamples within SNR groups, seed 0)

| method | Pd paper-style [95% CI] | Pd strict [95% CI] | RMSE deg [95% CI] | dropped |
|---|---|---|---|---|
| all-neural (SC on) | 0.7508 [0.7468, 0.7545] | 0.7508 [0.7468, 0.7545] | 0.3324 [0.3292, 0.3356] | 0 |
| all-neural (SC off) | 0.7457 [0.7418, 0.7496] | 0.7457 [0.7418, 0.7496] | 0.3417 [0.3384, 0.3446] | 0 |
| IABR-Net classical heat decoder | 0.7503 [0.7463, 0.7540] | 0.7503 [0.7463, 0.7540] | 0.3329 [0.3297, 0.3361] | 0 |
| IABR-v2 dual | 0.7551 [0.7513, 0.7587] | 0.7551 [0.7513, 0.7587] | 0.3337 [0.3304, 0.3368] | 0 |
| NOMP-only | 0.7581 [0.7544, 0.7618] | 0.7581 [0.7544, 0.7618] | 0.3277 [0.3243, 0.3307] | 0 |
| U-Net | 0.7366 [0.7327, 0.7405] | 0.6940 [0.6890, 0.6991] | 0.3611 [0.3577, 0.3644] | 538 |
| ResNet (Lloria et al., port) | 0.7103 [0.7063, 0.7146] | 0.6728 [0.6677, 0.6779] | 0.3762 [0.3727, 0.3796] | 481 |
| network only | 0.4507 [0.4460, 0.4551] | 0.4507 [0.4460, 0.4551] | 0.5660 [0.5625, 0.5696] | 0 |

| paired difference | d Pd paper-style | d Pd strict | d RMSE deg |
|---|---|---|---|
| all-neural (SC on) - U-Net | +0.0142 [+0.0108, +0.0176] | +0.0568 [+0.0530, +0.0605] | -0.0286 [-0.0324, -0.0249] |
| all-neural (SC on) - NOMP-only | -0.0073 [-0.0091, -0.0056] | -0.0073 [-0.0091, -0.0056] | +0.0048 [+0.0027, +0.0070] |
| all-neural (SC on) - IABR-Net classical heat decoder | +0.0005 [-0.0002, +0.0011] | +0.0005 [-0.0002, +0.0011] | -0.0005 [-0.0016, +0.0007] |
| all-neural (SC off) - U-Net | +0.0091 [+0.0056, +0.0125] | +0.0517 [+0.0479, +0.0554] | -0.0194 [-0.0232, -0.0156] |
| all-neural (SC off) - NOMP-only | -0.0124 [-0.0142, -0.0106] | -0.0124 [-0.0142, -0.0106] | +0.0140 [+0.0116, +0.0163] |
| all-neural (SC off) - IABR-Net classical heat decoder | -0.0046 [-0.0059, -0.0033] | -0.0046 [-0.0059, -0.0033] | +0.0088 [+0.0066, +0.0109] |
| all-neural (SC on) - all-neural (SC off) | +0.0051 [+0.0038, +0.0062] | +0.0051 [+0.0038, +0.0062] | -0.0092 [-0.0111, -0.0074] |
| all-neural (SC on) - ResNet (Lloria et al., port) | +0.0404 [+0.0369, +0.0439] | +0.0780 [+0.0737, +0.0821] | -0.0438 [-0.0479, -0.0399] |

"dropped" = scenes with fewer than L detections (excluded by the paper-style Pd, counted as 2L misses by the strict Pd). Methods that always output L paths have paper-style = strict.

### Official bank per SNR (paper-style Pd; per-SNR CIs from a paired bootstrap inside that SNR group)

| SNR dB | all-neural (SC on) | all-neural (SC off) | IABR-Net classical heat decoder | IABR-v2 dual | NOMP-only | U-Net | ResNet (Lloria et al., port) | network only | all-neural (SC on) - NOMP [95% CI] | all-neural (SC on) - U-Net [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| -10 | 0.2613 | 0.2613 | 0.2602 | 0.2630 | 0.2618 | 0.2225 (0.2027) | 0.2040 | 0.2517 | -0.0005 [-0.0062, +0.0050] | +0.0389 [+0.0272, +0.0511] |
| -5 | 0.5038 | 0.5032 | 0.5042 | 0.5067 | 0.5063 | 0.4708 (0.4143) | 0.4366 | 0.4548 | -0.0025 [-0.0070, +0.0020] | +0.0330 [+0.0213, +0.0446] |
| 0 | 0.6858 | 0.6870 | 0.6855 | 0.6915 | 0.6907 | 0.6788 (0.5967) | 0.6393 | 0.5537 | -0.0048 [-0.0098, -0.0002] | +0.0070 [-0.0046, +0.0184] |
| 5 | 0.8153 | 0.8137 | 0.8142 | 0.8187 | 0.8198 | 0.8129 (0.7478) | 0.7789 | 0.5407 | -0.0045 [-0.0088, -0.0002] | +0.0025 [-0.0071, +0.0126] |
| 10 | 0.8882 | 0.8837 | 0.8878 | 0.8955 | 0.8993 | 0.8885 (0.8325) | 0.8623 | 0.5027 | -0.0112 [-0.0167, -0.0057] | -0.0003 [-0.0097, +0.0086] |
| 15 | 0.9360 | 0.9285 | 0.9355 | 0.9390 | 0.9448 | 0.9244 (0.9032) | 0.8989 | 0.4508 | -0.0088 [-0.0132, -0.0043] | +0.0116 [+0.0044, +0.0186] |
| 20 | 0.9532 | 0.9407 | 0.9512 | 0.9582 | 0.9662 | 0.9440 (0.9280) | 0.9253 | 0.4278 | -0.0130 [-0.0175, -0.0088] | +0.0091 [+0.0024, +0.0160] |
| 25 | 0.9625 | 0.9477 | 0.9640 | 0.9687 | 0.9758 | 0.9508 (0.9270) | 0.9376 | 0.4235 | -0.0133 [-0.0183, -0.0087] | +0.0117 [+0.0044, +0.0193] |

Figure: `fig_pd_vs_snr.png` (left: Pd vs SNR for every method; right: paired differences all-neural minus NOMP-only / U-Net / classical-decoder IABR-Net with 95% CIs).

The all-neural pipeline is tied with NOMP below 0 dB and loses 0.004-0.013 Pd from 0 dB upward (CIs exclude 0 at every SNR >= 0 dB); it beats U-Net mainly at low SNR (-10/-5 dB) and at 15-25 dB.

## Table II banks (phase errors delta_max = 1, 2, 5 deg; N=8000 each)

| bank | all-neural SC on | SC off | classical-decoder IABR-Net | IABR-v2 dual | NOMP-only | U-Net (strict) | ResNet port (strict) | d vs U-Net | d vs NOMP-only | d vs classical decoder |
|---|---|---|---|---|---|---|---|---|---|---|
| official | 0.7508 | 0.7457 | 0.7503 | 0.7551 | 0.7581 | 0.7366 (0.6940) | 0.7103 (0.6728) | +0.0142 [+0.0108, +0.0176] | -0.0073 [-0.0091, -0.0056] | +0.0005 [-0.0002, +0.0011] |
| T2_d1 | 0.7500 | 0.7445 | 0.7493 | 0.7543 | 0.7573 | 0.7359 (0.6979) | 0.7115 (0.6763) | +0.0141 [+0.0108, +0.0174] | -0.0073 [-0.0089, -0.0056] | +0.0007 [-0.0000, +0.0015] |
| T2_d2 | 0.7430 | 0.7372 | 0.7422 | 0.7482 | 0.7515 | 0.7335 (0.6895) | 0.7105 (0.6710) | +0.0095 [+0.0061, +0.0130] | -0.0085 [-0.0102, -0.0069] | +0.0008 [-0.0000, +0.0015] |
| T2_d5 | 0.7417 | 0.7363 | 0.7412 | 0.7452 | 0.7468 | 0.7277 (0.6946) | 0.7020 (0.6720) | +0.0140 [+0.0107, +0.0172] | -0.0051 [-0.0068, -0.0034] | +0.0004 [-0.0003, +0.0012] |

Full per-method CI tables and per-SNR tables for T2_d1/T2_d2/T2_d5: `tables.md`.

## Comparison with published work (same benchmark: the authors' official test set, L=3, 16x16, SNR -10..25 dB, 1000 scenes per SNR)

| method | type | parameters | Pd paper-style (mean over SNR) [95% CI] | Pd strict | RMSE deg | Pd @ 0 dB | Pd @ 20 dB | source of the numbers |
|---|---|---|---|---|---|---|---|---|
| ResNet (Lloria et al., port) | DL, image-to-image + blob detection (Lloria et al., TVT 2026 / earlier ResNet paper) | 466,321 | 0.7103 [0.7063, 0.7146] | 0.6728 | 0.3762 | 0.6393 | 0.9253 | ResNet port of official weights, validated against the authors' repo results (max |d Pd| per SNR 0.0004) |
| U-Net | DL, image-to-image + blob detection (Lloria et al., TVT 2026) | 31,261,441 | 0.7366 [0.7327, 0.7405] | 0.6940 | 0.3611 | 0.6788 | 0.9440 | U-Net port of official weights, validated in notebook check V_unet_port (max |d Pd| 0.0002) |
| all-neural (SC on) | DL: CNN heatmap + IABC + learned unrolled decoder (this work, all-neural) | 196,505 | 0.7508 [0.7468, 0.7545] | 0.7508 | 0.3324 | 0.6858 | 0.9532 | s2/s3 here |
| IABR-Net classical heat decoder | CNN heatmap + IABC + classical Newton/cyclic/self-cal decoder (this work) | 191,702 | 0.7503 [0.7463, 0.7540] | 0.7503 | 0.3329 | 0.6855 | 0.9512 | new_results/preds_heat |
| IABR-v2 dual | CNN + IABC + dual-seeded classical decoder (this work, v2) | 191,702 | 0.7551 [0.7513, 0.7587] | 0.7551 | 0.3337 | 0.6915 | 0.9582 | pred__IABR-v2 cache |
| NOMP-only | model-based reference: NOMP greedy + Newton + cyclic refinement, known L, no network | 0 | 0.7581 [0.7544, 0.7618] | 0.7581 | 0.3277 | 0.6907 | 0.9662 | pred__NOMP_no_network (independently re-implemented in verify/) |

Paper-printed values for reference (TVT 2026, Table II, delta_max = 0, official test set): ResNet Pd 0.643 / 0.925 and RMSE 0.458 / 0.253 at 0 / 20 dB; U-Net Pd 0.679 / 0.945, RMSE 0.454 / 0.230. Our ports give ResNet 0.6393 / 0.9253 (RMSE 0.4578 / 0.2534) and U-Net 0.6788 / 0.9440. The paper's Pd is the paper-style Pd (dropped scenes excluded). The paper also lists TSDCE and DFT-CEA (Pd 0.524 / 0.885 and 0.622 / 0.891 at 0 / 20 dB, Table II); those were not re-implemented here.

### ResNet port validation (`s5_resnet.log`, `s5_resnet_validation.json`)

* Architecture from `DL_DOA/src/tvt_models.py` (`Resnet`): Conv2DTranspose(12, 5x5, stride 2, same) -> 64 residual blocks (two 5x5 convs with 12 filters + BatchNorm, ReLU, identity skip) -> Conv2DTranspose(1, 5x5, stride 2, same); weights read with h5py from `inf_model_007_256_resnet.h5` (128 conv, 128 BN, 2 transposed-conv layers, matched in creation order). Keras "same" transposed convolution was checked against TensorFlow's definition (adjoint of a SAME stride-2 conv, implemented with autograd): exact (0.00e+00); the naive PyTorch padding would differ by 7.98.
* Post-processing identical to the authors' `run_inference_and_metrics_resnet` (OpenCV blob detector, top-L by amplitude, `peaks_to_angles(sigma=0.07, M=256)`), input `upsample64(Y16)` exactly as for the cached U-Net predictions.

| SNR dB | Pd published (authors' repo `resnet_pd.pkl`) | Pd our port | RMSE published | RMSE our port |
|---|---|---|---|---|
| -10 | 0.2043 | 0.2040 | 0.5532 | 0.5526 |
| -5 | 0.4366 | 0.4366 | 0.5118 | 0.5117 |
| 0 | 0.6396 | 0.6393 | 0.4581 | 0.4578 |
| 5 | 0.7790 | 0.7789 | 0.3920 | 0.3918 |
| 10 | 0.8623 | 0.8623 | 0.3256 | 0.3255 |
| 15 | 0.8987 | 0.8989 | 0.2792 | 0.2794 |
| 20 | 0.9250 | 0.9253 | 0.2528 | 0.2534 |
| 25 | 0.9378 | 0.9376 | 0.2377 | 0.2373 |

max |d Pd| = 0.0004 -> PASS (same 0.01 threshold as the U-Net port check). Against the paper's Table II rows with phase errors (our regenerated T2 banks are new random draws of the same impairment model, so agreement is expected only up to sampling noise):

| delta_max | ResNet Pd 0 dB paper / ours | ResNet Pd 20 dB paper / ours | U-Net Pd 0 dB paper / ours | U-Net Pd 20 dB paper / ours |
|---|---|---|---|---|
| 1 deg | 0.643 / 0.6350 | 0.923 / 0.9326 | 0.678 / 0.6765 | 0.945 / 0.9518 |
| 2 deg | 0.642 / 0.6392 | 0.921 / 0.9205 | 0.677 / 0.6816 | 0.941 / 0.9389 |
| 5 deg | 0.638 / 0.6452 | 0.909 / 0.9054 | 0.677 / 0.6795 | 0.925 / 0.9235 |

## All banks (paper-style Pd, mean over SNR groups; d = paired difference of all-neural SC on minus reference with 95% CI)

| bank | N | L | all-neural SC on | SC off | classical decoder | IABR-v2 dual | NOMP-only | U-Net | network only | d vs U-Net | d vs NOMP-only | d vs classical decoder |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **L=3 test banks** | | | | | | | | | | | | |
| official | 8000 | 3 | 0.7508 | 0.7457 | 0.7503 | 0.7551 | 0.7581 | 0.7366 | 0.4507 | +0.0142 [+0.0108, +0.0176] | -0.0073 [-0.0091, -0.0056] | +0.0005 [-0.0002, +0.0011] |
| T2_d1 | 8000 | 3 | 0.7500 | 0.7445 | 0.7493 | 0.7543 | 0.7573 | 0.7359 | - | +0.0141 [+0.0108, +0.0174] | -0.0073 [-0.0089, -0.0056] | +0.0007 [-0.0000, +0.0015] |
| T2_d2 | 8000 | 3 | 0.7430 | 0.7372 | 0.7422 | 0.7482 | 0.7515 | 0.7335 | - | +0.0095 [+0.0061, +0.0130] | -0.0085 [-0.0102, -0.0069] | +0.0008 [-0.0000, +0.0015] |
| T2_d5 | 8000 | 3 | 0.7417 | 0.7363 | 0.7412 | 0.7452 | 0.7468 | 0.7277 | 0.4478 | +0.0140 [+0.0107, +0.0172] | -0.0051 [-0.0068, -0.0034] | +0.0004 [-0.0003, +0.0012] |
| gain_g0.5_snr0 | 500 | 3 | 0.7017 | 0.6990 | 0.7020 | 0.7070 | 0.7047 | 0.6794 | - | +0.0222 [+0.0060, +0.0374] | -0.0030 [-0.0100, +0.0037] | -0.0003 [-0.0030, +0.0020] |
| gain_g0.5_snr15 | 500 | 3 | 0.9300 | 0.9173 | 0.9307 | 0.9350 | 0.9393 | 0.9199 | - | +0.0101 [-0.0002, +0.0199] | -0.0093 [-0.0160, -0.0027] | -0.0007 [-0.0033, +0.0020] |
| gain_g1_snr0 | 500 | 3 | 0.7033 | 0.7030 | 0.7027 | 0.7080 | 0.7083 | 0.6982 | - | +0.0051 [-0.0098, +0.0213] | -0.0050 [-0.0120, +0.0013] | +0.0007 [-0.0020, +0.0040] |
| gain_g1_snr15 | 500 | 3 | 0.9297 | 0.9247 | 0.9297 | 0.9340 | 0.9350 | 0.9220 | - | +0.0077 [-0.0029, +0.0178] | -0.0053 [-0.0127, +0.0017] | +0.0000 [-0.0027, +0.0027] |
| gain_g2_snr0 | 500 | 3 | 0.7103 | 0.7117 | 0.7103 | 0.7147 | 0.7143 | 0.6819 | 0.5490 | +0.0284 [+0.0118, +0.0447] | -0.0040 [-0.0113, +0.0033] | +0.0000 [-0.0023, +0.0020] |
| gain_g2_snr15 | 500 | 3 | 0.9200 | 0.9043 | 0.9173 | 0.9217 | 0.9167 | 0.8855 | - | +0.0345 [+0.0237, +0.0459] | +0.0033 [-0.0053, +0.0117] | +0.0027 [+0.0000, +0.0060] |
| gain_g4_snr0 | 500 | 3 | 0.6850 | 0.6853 | 0.6843 | 0.6927 | 0.6893 | 0.6688 | - | +0.0162 [+0.0004, +0.0321] | -0.0043 [-0.0127, +0.0037] | +0.0007 [-0.0017, +0.0033] |
| gain_g4_snr15 | 500 | 3 | 0.9100 | 0.8847 | 0.9110 | 0.9123 | 0.8697 | 0.8126 | 0.4780 | +0.0974 [+0.0817, +0.1130] | +0.0403 [+0.0293, +0.0513] | -0.0010 [-0.0043, +0.0023] |
| oodphase_d10_snr0 | 500 | 3 | 0.6907 | 0.6907 | 0.6910 | 0.6957 | 0.6947 | 0.6936 | - | -0.0029 [-0.0195, +0.0138] | -0.0040 [-0.0110, +0.0030] | -0.0003 [-0.0030, +0.0027] |
| oodphase_d10_snr15 | 500 | 3 | 0.9093 | 0.8990 | 0.9117 | 0.9140 | 0.9127 | 0.8888 | - | +0.0206 [+0.0088, +0.0315] | -0.0033 [-0.0113, +0.0040] | -0.0023 [-0.0063, +0.0013] |
| oodphase_d15_snr0 | 500 | 3 | 0.6717 | 0.6703 | 0.6683 | 0.6763 | 0.6750 | 0.6659 | - | +0.0057 [-0.0098, +0.0214] | -0.0033 [-0.0097, +0.0027] | +0.0033 [+0.0000, +0.0073] |
| oodphase_d15_snr15 | 500 | 3 | 0.8653 | 0.8523 | 0.8667 | 0.8693 | 0.8633 | 0.8454 | 0.4917 | +0.0200 [+0.0076, +0.0327] | +0.0020 [-0.0070, +0.0113] | -0.0013 [-0.0037, +0.0010] |
| phase_d0_snr0 | 500 | 3 | 0.6807 | 0.6800 | 0.6803 | 0.6837 | 0.6817 | 0.6784 | 0.5487 | +0.0023 [-0.0150, +0.0198] | -0.0010 [-0.0077, +0.0050] | +0.0003 [-0.0027, +0.0040] |
| phase_d0_snr15 | 500 | 3 | 0.9383 | 0.9290 | 0.9370 | 0.9413 | 0.9497 | 0.9344 | 0.4370 | +0.0040 [-0.0071, +0.0150] | -0.0113 [-0.0163, -0.0067] | +0.0013 [-0.0013, +0.0043] |
| phase_d1_snr0 | 500 | 3 | 0.6847 | 0.6817 | 0.6840 | 0.6870 | 0.6900 | 0.6774 | - | +0.0073 [-0.0097, +0.0242] | -0.0053 [-0.0110, +0.0007] | +0.0007 [-0.0017, +0.0033] |
| phase_d1_snr15 | 500 | 3 | 0.9263 | 0.9197 | 0.9257 | 0.9353 | 0.9417 | 0.9223 | - | +0.0040 [-0.0081, +0.0163] | -0.0153 [-0.0227, -0.0083] | +0.0007 [-0.0020, +0.0033] |
| phase_d2_snr0 | 500 | 3 | 0.6983 | 0.6977 | 0.6983 | 0.7033 | 0.7077 | 0.6774 | - | +0.0209 [+0.0063, +0.0364] | -0.0093 [-0.0157, -0.0037] | +0.0000 [-0.0023, +0.0027] |
| phase_d2_snr15 | 500 | 3 | 0.9283 | 0.9160 | 0.9270 | 0.9310 | 0.9393 | 0.9217 | - | +0.0067 [-0.0044, +0.0180] | -0.0110 [-0.0167, -0.0057] | +0.0013 [-0.0003, +0.0033] |
| phase_d5_snr0 | 500 | 3 | 0.7107 | 0.7107 | 0.7100 | 0.7140 | 0.7153 | 0.6948 | - | +0.0159 [-0.0005, +0.0327] | -0.0047 [-0.0113, +0.0013] | +0.0007 [-0.0017, +0.0037] |
| phase_d5_snr15 | 500 | 3 | 0.9177 | 0.9110 | 0.9143 | 0.9220 | 0.9330 | 0.9119 | - | +0.0057 [-0.0055, +0.0168] | -0.0153 [-0.0227, -0.0077] | +0.0033 [+0.0007, +0.0063] |
| tail_snr-20 | 500 | 3 | 0.0313 | 0.0317 | 0.0310 | 0.0317 | 0.0303 | 0.0240 | - | +0.0073 [-0.0001, +0.0149] | +0.0010 [-0.0033, +0.0053] | +0.0003 [-0.0007, +0.0013] |
| tail_snr-25 | 500 | 3 | 0.0207 | 0.0220 | 0.0207 | 0.0193 | 0.0200 | 0.0247 | - | -0.0040 [-0.0110, +0.0030] | +0.0007 [-0.0037, +0.0050] | +0.0000 [-0.0010, +0.0010] |
| tail_snr30 | 500 | 3 | 0.9693 | 0.9537 | 0.9680 | 0.9743 | 0.9813 | 0.9582 | - | +0.0111 [+0.0007, +0.0205] | -0.0120 [-0.0173, -0.0070] | +0.0013 [-0.0020, +0.0057] |
| tail_snr35 | 500 | 3 | 0.9783 | 0.9527 | 0.9760 | 0.9833 | 0.9893 | 0.9643 | - | +0.0140 [+0.0064, +0.0218] | -0.0110 [-0.0173, -0.0047] | +0.0023 [-0.0003, +0.0053] |
| **L != 3 test banks (decoder trained with L=3 only)** | | | | | | | | | | | | |
| L10_snr0 | 500 | 10 | 0.4493 | 0.4481 | 0.4477 | 0.4566 | 0.4551 | 0.4210 | - | +0.0283 [+0.0122, +0.0443] | -0.0058 [-0.0123, +0.0005] | +0.0016 [-0.0003, +0.0036] |
| L10_snr15 | 500 | 10 | 0.8029 | 0.8017 | 0.8022 | 0.8378 | 0.8423 | 0.7941 | - | +0.0088 [-0.0022, +0.0192] | -0.0394 [-0.0471, -0.0321] | +0.0007 [-0.0021, +0.0037] |
| L1_snr0 | 500 | 1 | 0.8340 | 0.8340 | 0.8330 | 0.8320 | 0.8310 | 0.8020 | - | +0.0320 [+0.0160, +0.0480] | +0.0030 [-0.0020, +0.0080] | +0.0010 [-0.0040, +0.0050] |
| L1_snr15 | 500 | 1 | 0.9640 | 0.9640 | 0.9640 | 0.9640 | 0.9630 | 0.9550 | - | +0.0090 [-0.0010, +0.0180] | +0.0010 [-0.0030, +0.0060] | +0.0000 [-0.0040, +0.0040] |
| L2_snr0 | 500 | 2 | 0.7495 | 0.7475 | 0.7490 | 0.7530 | 0.7550 | 0.7361 | - | +0.0134 [-0.0041, +0.0306] | -0.0055 [-0.0125, +0.0005] | +0.0005 [-0.0015, +0.0025] |
| L2_snr15 | 500 | 2 | 0.9525 | 0.9455 | 0.9510 | 0.9535 | 0.9590 | 0.9479 | - | +0.0046 [-0.0052, +0.0143] | -0.0065 [-0.0120, -0.0015] | +0.0015 [-0.0015, +0.0050] |
| L4_snr0 | 500 | 4 | 0.6435 | 0.6395 | 0.6422 | 0.6508 | 0.6482 | 0.6250 | - | +0.0185 [+0.0022, +0.0341] | -0.0048 [-0.0115, +0.0018] | +0.0012 [-0.0015, +0.0043] |
| L4_snr15 | 500 | 4 | 0.9163 | 0.9107 | 0.9165 | 0.9255 | 0.9290 | 0.9106 | - | +0.0056 [-0.0043, +0.0155] | -0.0128 [-0.0195, -0.0060] | -0.0002 [-0.0035, +0.0025] |
| L5_snr0 | 500 | 5 | 0.6034 | 0.6020 | 0.6026 | 0.6054 | 0.6074 | 0.5841 | - | +0.0193 [+0.0053, +0.0331] | -0.0040 [-0.0106, +0.0022] | +0.0008 [-0.0022, +0.0038] |
| L5_snr15 | 500 | 5 | 0.9008 | 0.8934 | 0.9000 | 0.9134 | 0.9214 | 0.8937 | - | +0.0071 [-0.0045, +0.0181] | -0.0206 [-0.0288, -0.0126] | +0.0008 [-0.0020, +0.0040] |
| L6_snr0 | 500 | 6 | 0.5592 | 0.5592 | 0.5583 | 0.5652 | 0.5667 | 0.5459 | - | +0.0132 [-0.0017, +0.0282] | -0.0075 [-0.0142, -0.0010] | +0.0008 [-0.0022, +0.0038] |
| L6_snr15 | 500 | 6 | 0.8750 | 0.8665 | 0.8768 | 0.8945 | 0.8960 | 0.8598 | - | +0.0152 [+0.0036, +0.0266] | -0.0210 [-0.0292, -0.0135] | -0.0018 [-0.0052, +0.0013] |
| L7_snr0 | 500 | 7 | 0.5369 | 0.5371 | 0.5367 | 0.5441 | 0.5423 | 0.5151 | - | +0.0217 [+0.0088, +0.0347] | -0.0054 [-0.0117, +0.0007] | +0.0001 [-0.0020, +0.0023] |
| L7_snr15 | 500 | 7 | 0.8494 | 0.8411 | 0.8489 | 0.8716 | 0.8797 | 0.8407 | - | +0.0088 [-0.0039, +0.0209] | -0.0303 [-0.0390, -0.0223] | +0.0006 [-0.0019, +0.0030] |
| L8_snr0 | 500 | 8 | 0.4966 | 0.4964 | 0.4983 | 0.5028 | 0.5019 | 0.4746 | 0.4422 | +0.0220 [+0.0083, +0.0364] | -0.0052 [-0.0111, +0.0006] | -0.0016 [-0.0042, +0.0009] |
| L8_snr15 | 500 | 8 | 0.8349 | 0.8275 | 0.8343 | 0.8628 | 0.8651 | 0.8230 | 0.4689 | +0.0119 [-0.0002, +0.0232] | -0.0302 [-0.0383, -0.0224] | +0.0006 [-0.0026, +0.0045] |
| sep_10deg_snr15 | 500 | 2 | 0.9815 | 0.9775 | 0.9820 | 0.9955 | 0.9955 | 0.9725 | - | +0.0090 [-0.0034, +0.0208] | -0.0140 [-0.0240, -0.0055] | -0.0005 [-0.0030, +0.0020] |
| sep_1deg_snr15 | 500 | 2 | 0.4645 | 0.4650 | 0.4700 | 0.4795 | 0.4990 | 0.3214 | - | +0.1431 [-0.0492, +0.3162] | -0.0345 [-0.0450, -0.0245] | -0.0055 [-0.0095, -0.0020] |
| sep_20deg_snr15 | 500 | 2 | 0.9960 | 0.9955 | 0.9960 | 0.9960 | 0.9950 | 0.9955 | - | +0.0005 [-0.0040, +0.0051] | +0.0010 [+0.0000, +0.0025] | +0.0000 [+0.0000, +0.0000] |
| sep_2deg_snr15 | 500 | 2 | 0.3400 | 0.3375 | 0.3415 | 0.4550 | 0.5880 | 0.2917 | 0.2885 | +0.0483 [-0.0275, +0.1301] | -0.2480 [-0.2760, -0.2205] | -0.0015 [-0.0095, +0.0060] |
| sep_30deg_snr15 | 500 | 2 | 0.9955 | 0.9950 | 0.9945 | 0.9955 | 0.9950 | 0.9960 | - | -0.0005 [-0.0035, +0.0021] | +0.0005 [+0.0000, +0.0015] | +0.0010 [+0.0000, +0.0030] |
| sep_3deg_snr15 | 500 | 2 | 0.3070 | 0.2835 | 0.2990 | 0.5485 | 0.7115 | 0.5426 | - | -0.2356 [-0.3066, -0.1651] | -0.4045 [-0.4310, -0.3775] | +0.0080 [-0.0035, +0.0195] |
| sep_5deg_snr15 | 500 | 2 | 0.5520 | 0.4995 | 0.5280 | 0.8595 | 0.8970 | 0.8693 | 0.4435 | -0.3173 [-0.3554, -0.2785] | -0.3450 [-0.3760, -0.3140] | +0.0240 [+0.0110, +0.0375] |
| **tuning banks (used to tune other stages; no baseline caches)** | | | | | | | | | | | | |
| tune_L6 | 300 | 6 | 0.7167 | 0.7072 | 0.7147 | - | - | - | - | - | - | +0.0019 [-0.0006, +0.0047] |
| tune_clean | 600 | 3 | 0.7922 | 0.7828 | 0.7922 | - | - | - | - | - | - | +0.0000 [-0.0025, +0.0025] |
| tune_d5 | 300 | 3 | 0.8106 | 0.8050 | 0.8117 | - | - | - | - | - | - | -0.0011 [-0.0050, +0.0028] |
| tune_g3 | 300 | 3 | 0.8067 | 0.7972 | 0.8050 | - | - | - | - | - | - | +0.0017 [-0.0022, +0.0072] |

## Bank counts (95% CI of the paired difference: above 0 / below 0 / containing 0)

| bank group | difference | Pd paper-style (>0 / <0 / contains 0) | Pd strict (>0 / <0 / contains 0) | banks with CI > 0 (paper-style) |
|---|---|---|---|---|
| L=3 test banks | all-neural (SC on) - U-Net | 14 / 0 / 14 | 26 / 0 / 2 | 14 banks |
| L=3 test banks | all-neural (SC on) - NOMP-only | 1 / 12 / 15 | 1 / 12 / 15 | gain_g4_snr15 |
| L=3 test banks | all-neural (SC on) - IABR-Net classical heat decoder | 1 / 0 / 27 | 1 / 0 / 27 | phase_d5_snr15 |
| L=3 test banks | all-neural (SC off) - U-Net | 10 / 1 / 17 | 24 / 0 / 4 | 10 banks |
| L=3 test banks | all-neural (SC off) - NOMP-only | 1 / 17 / 10 | 1 / 17 / 10 | gain_g4_snr15 |
| L=3 test banks | all-neural (SC off) - IABR-Net classical heat decoder | 0 / 14 / 14 | 0 / 14 / 14 |  |
| L=3 test banks | all-neural (SC on) - all-neural (SC off) | 15 / 1 / 12 | 15 / 1 / 12 | 15 banks |
| L=3 test banks | all-neural (SC on) - ResNet (Lloria et al., port) | 4 / 0 / 0 | 4 / 0 / 0 | official, T2_d1, T2_d2, T2_d5 |
| L!=3 test banks | all-neural (SC on) - U-Net | 7 / 2 / 14 | 21 / 0 / 2 | 7 banks |
| L!=3 test banks | all-neural (SC on) - NOMP-only | 0 / 13 / 10 | 0 / 13 / 10 |  |
| L!=3 test banks | all-neural (SC on) - IABR-Net classical heat decoder | 1 / 1 / 21 | 1 / 1 / 21 | sep_5deg_snr15 |
| L!=3 test banks | all-neural (SC off) - U-Net | 5 / 2 / 16 | 20 / 1 / 2 | L10_snr0, L1_snr0, L5_snr0, L7_snr0, L8_snr0 |
| L!=3 test banks | all-neural (SC off) - NOMP-only | 0 / 16 / 7 | 0 / 16 / 7 |  |
| L!=3 test banks | all-neural (SC off) - IABR-Net classical heat decoder | 0 / 8 / 15 | 0 / 8 / 15 |  |
| L!=3 test banks | all-neural (SC on) - all-neural (SC off) | 9 / 0 / 14 | 9 / 0 / 14 | 9 banks |
| tuning banks (used to tune other stages) | all-neural (SC on) - IABR-Net classical heat decoder | 0 / 0 / 4 | 0 / 0 / 4 |  |
| tuning banks (used to tune other stages) | all-neural (SC off) - IABR-Net classical heat decoder | 0 / 4 / 0 | 0 / 4 / 0 |  |
| tuning banks (used to tune other stages) | all-neural (SC on) - all-neural (SC off) | 4 / 0 / 0 | 4 / 0 / 0 | tune_L6, tune_clean, tune_d5, tune_g3 |

Notes: L=3 test banks = official, T2_d1/2/5, gain_*, oodphase_*, phase_*, tail_* (28); L != 3 = L1..L10 and sep_* (23). A bank counts as "contains 0" when the CI touches 0. Where all-neural is below NOMP-only on L != 3 banks the deficit is largest at 15 dB with many paths (L5-L10: -0.02 to -0.04) and for closely spaced pairs (sep_2deg/3deg/5deg: -0.25 to -0.40, a limitation of 32x32 heatmap seeding shared with the classical heat decoder).

## Scene-level agreement with the classical heat-seeded decoder (`s6_agreement.log`)

| bank | SC on: scenes with max angle diff < 0.01 / 0.1 / 1 deg | SC off: same | scenes all paths ok: both / only all-neural / only classical / neither |
|---|---|---|---|
| official | 0.088 / 0.855 / 0.976 | 0.044 / 0.575 / 0.919 | 3463 / 36 / 45 / 4456 |
| T2_d1 | 0.088 / 0.863 / 0.977 | 0.042 / 0.580 / 0.916 | 3498 / 46 / 37 / 4419 |
| T2_d2 | 0.094 / 0.862 / 0.976 | 0.047 / 0.578 / 0.913 | 3364 / 43 / 36 / 4557 |
| T2_d5 | 0.099 / 0.861 / 0.976 | 0.045 / 0.558 / 0.911 | 3247 / 40 / 33 / 4680 |

## Latency (CPU, single thread; `s4_latency.log`)

Windows-11-10.0.26200-SP0, numpy 2.3.5, torch 2.7.1+cu118, torch threads 1; OMP/OPENBLAS/MKL/NUMEXPR = 1 before import. Official-bank scenes (L=3) drawn with np.random.default_rng(0) (same draw as verify/latency.py); 5 warm-up calls, then the median of 60 timed calls at batch 1 (60 distinct scenes) and 40 timed calls at batch 256 (4 distinct batches). No other heavy process was running.

| pipeline | batch 1: ms/scene (p10-p90) | batch 256: ms/call | batch 256: ms/scene |
|---|---|---|---|
| NOMP greedy, verify nomp_mine | 4.80 (4.62-5.08) | 194.7 | 0.760 |
| NOMP greedy, notebook nomp_greedy | 6.89 (6.47-7.57) | 378.7 | 1.479 |
| CNN forward only | 5.88 (5.60-6.48) | 550.6 | 2.151 |
| CNN + classical heat-seeded decoder (IABR-Net classical) | 12.27 (11.97-12.84) | 993.8 | 3.882 |
| CNN + learned decoder SC on (all-neural) | 101.41 (99.76-109.71) | 2083.7 | 8.139 |
| CNN + learned decoder SC off (all-neural) | 53.02 (51.77-60.57) | 1426.5 | 5.572 |
| learned decoder alone, SC on | 97.50 (93.96-126.56) | 1565.1 | 6.114 |

The absolute times are lower than in `verify/latency.log` (NOMP 8.5 ms, CNN+decoder 24.7 ms at batch 1), which was measured with the machine under other load; the ratios are what matters and both runs are internally consistent. The learned decoder costs ~95 ms at batch 1 because it is ~50 sequential small torch calls (pre-steps, 3 cyclic rounds x L paths x 2 steps, LS solves, 2 SC iterations with 2 more rounds), each with 5 score evaluations; it amortises well at batch 256 but is still slower than the classical decoder.

## Data, seeds and files

* Banks: all 52 banks with a `net__` cache and truth (`s0_inventory.log`; `dldoa_test` has no truth). No new data were generated; all decoders are deterministic. Bootstrap seed 0 (2000 resamples within SNR groups, same indices for all methods of a bank); latency scene draw `default_rng(0)`. No tuning was done in this stage (the learned decoder and lam come from `lurd.pt`; self-calibration constants are the decoder's own).
* Classical heat-seeded decoder predictions: `new_results/preds_heat/<bank>.npz` where present, `verify/cache/heat__<bank>.npz` for sep_2deg_snr15/phase_d0_*, otherwise recomputed by `s2_predict.py` with the heat_main recipe (`decode(Hc, L, heat, "heat", SC=(1.0, 5.0))`); the recipe was checked to reproduce `preds_heat/L8_snr0.npz` exactly (max |d| 0.00e+00 rad).
* Network-only predictions exist only for the banks listed with a value; U-Net, NOMP-only and IABR-v2 dual come from the notebook caches `pred__*` (verified in `verify/REPORT.md`).
* Large files (not on D:, regenerable from the scripts): predictions `C:/Users/Milon/AppData/Local/Temp/claude/D--thesis/a5db9a29-d75e-4561-834b-cd0638a16d91/scratchpad/dr_cache/nn_decoder/<bank>__allneural_sc.npz`, `__allneural_nosc.npz`, `__heatcalc.npz`, `resnet__<bank>.npz` (+ `resnet_chunks/`), per-scene metric components `scene_stats/`.
* `results.json`: per bank, per method mean metrics (pd_paper, pd_strict, pd_source, rmse) with CIs, dropped counts, per-SNR metrics, all paired differences, per-SNR differences (8-SNR banks), source file of every method, and the bank counts.
* Logs from an earlier interrupted/partial pass are kept: `s3_stats_prelim_attempt1.log` (killed by a 590 s timeout), `s3_stats_prelim.log` (complete pass before the ResNet predictions existed; identical numbers for the other methods).

## Limitations

* Known L for every method (the published U-Net/ResNet also use known L for the top-L blobs). The learned decoder was trained only with L = 3; on L != 3 banks it still matches the classical decoder (21/23 CIs contain 0) but trails NOMP-only.
* All banks here are ideal-array or mild-impairment simulations; the stress results (position errors, low-resolution hardware, large impairments) are in `stress/` and were not re-run with the learned decoder.
* TSDCE and DFT-CEA from the published paper were not re-implemented; only their printed Table II values are quoted.


---

## SOURCE FILE: finetune/imp/REPORT.md
(original path: paper/evidence/deep_research/finetune/imp/REPORT.md)

# Fine-tuning IABR-Net for severe array imperfections: results

All numbers come from logs in this folder: `m4_physics.log`, `eval_main.log`, `eval_fresh.log`, `final_tables.log`, `make_report.log`, `train*.log`, `unit_gen.log`.
Pd is the paper Pd (|err| <= 1 deg), averaged over the SNR groups. Every method is given the true L = 3.
Differences are paired bootstrap 95% CIs (2000 resamples within SNR groups, seed 0). `*` means the CI excludes 0.
"Best classical" is the best of 9 classical methods, picked on each test bank itself, which favours the classical side. The 9 are:
- NOMP
- NOMP+SC default
- NOMP+SC tuned
- classical dual, with and without SC
- NOMP os8 rc6
- FFT-parabolic os4 / os16
- EB-ML-g5 (the strongest classical self-calibration, from the IABC-v2 adversarial stage)

## Status / provenance
- **Training:** `train_imp.py`, 3300 steps, batch 128, 61.7 min.
  - Run detached. After a crash it was resumed from the step-3000 checkpoint; the batch seeds are per step, so the resumed steps are deterministic.
  - Output: `cache/imp_ft.pt`. `final.pt` and `lurd.pt` were not touched.
- **Main evaluation:** `evaluate.py stress clean official` -> `eval_main.log`.
- **Fresh-seed replicates:** `evaluate.py fresh:M2 fresh:M6 fresh:M3 fresh:clean fresh:M8` -> `eval_fresh.log`.
  - There is no fresh:M1 run because M1 had no candidate win on the stress seeds.
- **Physics control:** `m4_physics.py` -> `m4_physics.log` / `.json`, full run on the stress and fresh banks.
- **Tables and figures:**
  - `final_tables.py` -> `final_tables.log`.
  - `make_report.py` -> `make_report.log`, `results.json`, `fig_M1/M2/M3/M4/M6/M8/train.png`. Re-run at 20:12 to include the fresh banks; the earlier log is kept as `make_report_attempt2.log`.
- **Checks:**
  - Y is identical to the stress run: NOMP estimates equal `stress/cache/preds__*` with max |diff| 0 in all 40 stress banks and all 8 M4 banks.
  - `unit_gen.py`: the vectorised training generator equals `stress_sim.generate` (max diff 0).
  - Smoke test: the reused decoder pieces equal the notebook `decode()` (max diff 0).
- **Seeds** (all used nowhere else, checked with grep):
  - training: `default_rng([71000000, step])`
  - monitoring batch: `[71000001, 0]`
  - stress: 5000 / 5015 (0 / 15 dB, 500 scenes)
  - fresh: 8400 / 8415 (1000 scenes per cell)
  - official: the frozen bank (8000)
  - bootstrap: seed 0
- **Large caches:** per-scene stats are at `C:/Users/Milon/AppData/Local/Temp/claude/D--thesis/a5db9a29-d75e-4561-834b-cd0638a16d91/scratchpad/dr_cache/finetune_imp/` (17 MB, temporary, can be regenerated from the seeds).
- **Corrector used:** the IABC-v2 stage decided REPLACE and its adversarial check confirmed it, with the rewording "fast learned alternative to classical ML self-cal". So the fine-tuned trunk was evaluated with three front ends:
  - its own fine-tuned IABC (`FT ...`)
  - IABC-v2b (`FT v2b ...`, v2b read-only from `iabc_v2/cache`)
  - no correction (`FT nocorr ...`)

## Step 0: M4 physics control (known quantised codebooks, no learning)
The receiver knows its quantised codebooks Wq, Fq. Two decoders use them:
- **LS-NOMP:** H = pinv(Wq^H) Y pinv(Fq), then NOMP.
- **MD-NOMP:** NOMP in the measurement domain, with the exact dictionary.

Conditioning:
- b = 4/3/2: Wq is unitary (cond 1).
- b = 1: rank 12 of 16, cond = inf.

Pd, stress seeds (fresh seeds in brackets):

| bits / SNR | NOMP | NOMP+SC tuned | LS-NOMP | MD-NOMP | clean NOMP | gap closed by MD |
|---|---|---|---|---|---|---|
| b3 / 15 dB | 0.882 (0.888) | 0.884 | 0.928 (0.933) | 0.927 (0.933) | 0.929 (0.933) | ~96% (~100%) |
| b2 / 15 dB | 0.755 (0.747) | 0.745 | 0.925 (0.936) | 0.924 (0.936) | 0.929 (0.933) | ~97% (~100%) |
| b1 / 15 dB | 0.295 (0.282) | 0.296 | 0.021 (0.019) | 0.902 (0.909) | 0.929 (0.933) | ~96% (~96%) |
| b3 / 0 dB | 0.675 (0.688) | 0.671 | 0.699 (0.706) | 0.700 (0.706) | 0.690 (0.704) | >100% |
| b2 / 0 dB | 0.574 (0.587) | 0.575 | 0.693 (0.699) | 0.693 (0.698) | 0.690 (0.704) | >100% (95%) |
| b1 / 0 dB | 0.191 (0.206) | 0.191 | 0.018 (0.018) | 0.657 (0.669) | 0.690 (0.704) | 93% (93%) |

- MD-NOMP minus NOMP is `*` in every cell with b <= 3, on both seed sets.
- For b <= 2 the known-codebook decoder beats NOMP by +0.11 to +0.63.
- At b = 1, LS fails (pinv of a rank-12 matrix) but MD works. Clean minus MD is +0.024 to +0.035*.
- **Verdict M4: the gap is a model-mismatch artefact. No network is needed.** A receiver that uses its own quantised codebook closes 93-100% of it.

## Step 1: Fine-tuning
- **Data mix:** 40% original distribution and 60% extended impairments, one family per sample:
  - M3: phase U(0, 45 deg) and gain U(0, 6 dB)
  - M2: position sigma U(0, 0.2)
  - M6: phase noise U(0, 30 deg)
  - M1: coupling rho U(0, 0.3)
  - L 1..9, SNR -15..24 dB
- **Loss:** the original loss, focal heatmap + 50 x IABC MSE.
  - The IABC term is masked for M1, M2 and M6. There, no per-antenna diagonal truth exists (coupling mixes antennas, position error is path-dependent, phase noise is per measurement), and a zero target would teach the IABC to switch off.
- **Optimiser:** Adam, warm-up 200 steps, cosine 3e-4 -> 1e-5, clip 5.
- **Heat loss on the fixed monitoring batch, first -> last step:**

  | slice | heat loss | IABC MSE |
  |---|---|---|
  | orig | 0.460 -> 0.468 | |
  | M1 | 0.535 -> 0.539 | |
  | M2 | 0.589 -> 0.486 | |
  | M3 | 0.654 -> 0.544 | 0.048 -> 0.039 |
  | M6 | 0.637 -> 0.610 | |

  M1 did not learn. The original distribution got slightly worse.

## Step 2: Main results
**Regression on the official bank (8000 scenes)** vs NOMP 0.7581:

| method | Pd | diff vs NOMP |
|---|---|---|
| FT dual+SC | 0.7501 | -0.008 [-0.010, -0.006]* (orig dual+SC 0.7551, so FT is -0.005* vs orig) |
| FT heat+SC | 0.7458 | -0.012* |
| FT nocorr dual+SC | 0.7580 | -0.000 |
| FT v2b dual+SC | 0.7571 | -0.001 [-0.002, +0.000] |
| FT nocorr heat+SC (= FT seeds on Ht+SC) | 0.7520 | -0.006* |
| FT network only | 0.4716 | orig 0.4506 |
| best classical (NOMP os8 rc6) | 0.7598 | |

- **Clean banks:** FT dual+SC costs -0.012* / -0.016* at 15 dB (stress / fresh). The nocorr and v2b front ends are neutral there.
- **The fine-tuned IABC itself is harmful on ideal hardware**, worse than the original.

**Candidate wins on the stress seeds and their fresh-seed replication.** Wins are against the best classical method, with the same variant on the fresh seeds; the protocol is fixed in `final_tables.py`.

| cell | variant | stress diff vs best | fresh diff vs best | fresh diff vs v2b+NOMP+SC tuned |
|---|---|---|---|---|
| M2 0.2 / 15 dB | FT heat+SC | +0.033* | +0.036 [+0.028, +0.044]* | +0.038* |
| M2 0.2 / 15 dB | FT seeds on raw Ht+SC | +0.032* | +0.035 [+0.028, +0.043]* | +0.038* |
| M6 30 / 15 dB | FT seeds on raw Ht+SC | +0.039* | +0.046 [+0.035, +0.057]* | +0.052* |
| M6 30 / 15 dB | FT heat+SC | +0.033* | +0.030* | +0.037* |
| M6 20 / 15 dB | FT seeds on raw Ht+SC | +0.025* | +0.016 [+0.009, +0.025]* | +0.021* |
| M6 20 / 15 dB | FT heat+SC (own IABC) | +0.016* | +0.006 [-0.002, +0.015] (not replicated) | +0.011* |
| M6 30 / 0 dB | FT seeds on raw Ht+SC | +0.010* | +0.016 [+0.009, +0.022]* | +0.021* |
| M8 0.5 / 15 dB (OOD) | FT seeds on raw Ht+SC | +0.013* | +0.008 [+0.002, +0.013]* | +0.008* |
| M3 45 deg / 0 dB | FT v2b heat+SC | +0.063* | +0.066 [+0.054, +0.077]* | +0.002 [-0.001, +0.005] |
| M3 30 deg / 0 dB | FT v2b dual+SC | +0.018* | +0.025* | +0.001 [-0.001, +0.003] |
| M3 45 deg / 0 dB | FT dual+SC | +0.006* | +0.012* | -0.052* |
| M3 6 dB / 15 dB | FT v2b dual+SC | +0.009* | +0.001 (not replicated) | +0.000 |
| M3 30 deg / 4 dB / 0 dB | FT dual+SC | +0.012* | +0.006 (not replicated) | -0.007 |

**Absolute Pd in the replicated win cells (fresh seeds):**

| cell | NOMP | FT seeds on raw Ht | oracle-seeded |
|---|---|---|---|
| M2 0.2 / 15 dB | 0.627 | 0.662 | 0.690 |
| M6 30 / 15 dB | 0.761 | 0.807 | 0.839 |
| M6 20 / 15 dB | 0.861 | 0.877 | 0.902 |

**Where the fine-tuned net does not help:**
- **M1:** no win. The FT pipelines are -0.005 to -0.020* vs the best classical method at 15 dB.
- **Mild M2 (0.02-0.05) and M6 (5-10 deg):** losses of -0.01 to -0.02*.
- **M3 at 15 dB:** EB-ML-g5 is best (e.g. 45 deg: 0.696). FT dual+SC is -0.024 to -0.084* vs it; FT v2b heat+SC 0.704 ties it.

**The dual decoder throws the M2/M6 gain away.**
- With learned seeds on raw Ht, the dual pick returns to NOMP: FT nocorr dual+SC is 0.626 at M2 0.2 and 0.757 at M6 30 (fresh).
- The lower-residual rule prefers NOMP's solution under the mismatched model, as in the ADC stage.
- So the win needs the heat-only path, which costs -0.006* on the official bank and -0.012* on clean 15 dB (fresh).

## Step 3: Ablation (heat seeds + SC)
The three variants:
- (a) FT seeds on raw Ht: learned seeds only
- (b) greedy NOMP on the FT-corrected Hc: learned correction only
- (c) FT seeds on FT Hc: both

| bank | (a) - NOMP+SC | (b) - NOMP+SC | (c) - (a): value of the correction | (c) - (b): value of the seeds |
|---|---|---|---|---|
| fresh M2 0.2 / 15 dB | +0.037* | +0.004 | +0.001 | +0.033* |
| fresh M6 30 / 15 dB | +0.050* | +0.006 | -0.016* | +0.028* |
| fresh M6 20 / 15 dB | +0.022* | +0.001 | -0.010* | +0.011* |
| fresh M6 30 / 0 dB | +0.017* | -0.005 | -0.009* | +0.013* |
| fresh M3 45 deg / 15 dB | +0.037* | +0.011* | +0.008* | +0.033* |
| fresh M3 30 deg / 4 dB / 15 dB | +0.035* | +0.063* | +0.038* | +0.011* |
| official | -0.006* | -0.008* | -0.005* | -0.004* |

- **M2 and M6:** the whole gain comes from the learned seeds. The learned correction adds nothing in M2 and is harmful in M6. This matches the physics: no per-antenna correction exists for those families.
- **M3:** both parts help. The fine-tuned correction is still far below IABC-v2b / EB-ML: at 45 deg / 15 dB, FT NOMP on Hc+SC scores 0.612 vs v2b+NOMP 0.700 and EB-ML-g5 0.696.
- **Where the M3 wins come from:** every replicated M3 win comes from the v2b corrector, not from fine-tuning. FT v2b minus v2b+NOMP+SC tuned is +0.000 to +0.002, n.s.
- **Fine-tuning vs the original CNN:**
  - The fine-tuning is what makes the seeds better: FT nocorr heat+SC minus orig heat+SC is +0.033 to +0.059* on the fresh M2/M6 win cells.
  - The original CNN's heat seeds on raw Ht were not run as a separate arm.
  - FT network only beats orig network only in 67 of 72 cells but stays at 0.45-0.61 Pd, far below every decoder.

## Step 4: Verdict per family
- **M4 (phase-shifter bits): NETWORK NOT NEEDED.** Decoding with the known quantised codebook (MD-NOMP) closes 93-100% of the gap at b = 3/2/1, at 0 and 15 dB, replicated. The M4 "NN opportunity" was a model-mismatch artefact.
- **M1 (coupling): NO GAIN.** Fine-tuning did not learn M1 (monitoring loss flat). FT pipelines lose to classical by up to 0.02*.
- **M2 (position errors): SMALL REPLICATED WIN, sigma = 0.2 at 15 dB only.**
  - Learned heat seeds on raw Ht: +0.035* vs the best classical method (NOMP), closing 56% of the oracle gap. The gain is from the learned seeds, not the correction.
  - There is no win at sigma <= 0.1 or at 0 dB, and mild cells lose about 0.01-0.02*.
- **M6 (phase noise): REPLICATED WIN at 20-30 deg.**
  - Learned seeds on raw Ht:

    | cell | diff vs NOMP (= best classical) |
    |---|---|
    | 30 deg / 15 dB | +0.046* |
    | 20 deg / 15 dB | +0.016* |
    | 30 deg / 0 dB | +0.016* |

  - These close 59% / 39% / 18% of the oracle gap. The gain is from the seeds; the learned correction hurts here.
  - At 5-10 deg the learned seeds lose about 0.01*.
- **M3 (large phase/gain): NO WIN FROM FINE-TUNING.**
  - The replicated wins (+0.025* at 30 deg / 0 dB, +0.066* at 45 deg / 0 dB vs EB-ML-g5, which gates itself off at 0 dB) all come from the IABC-v2b corrector. They equal v2b+NOMP+SC tuned (n.s.).
  - At 15 dB, EB-ML-g5 / v2b are best and the fine-tuned IABC is far worse.
- **M8 (near field, out-of-distribution control):** one small replicated win, +0.008* at 0.5 m / 15 dB (learned seeds on raw Ht). Losses elsewhere at 15 dB.
- **Regression:**
  - FT dual+SC with its own IABC fails the no-regression check on the official bank (-0.008*) and on clean (-0.012 to -0.016*).
  - With the v2b or no-correction front end, FT dual+SC is neutral (-0.001 / -0.000) but then has no wins, because the dual pick reverts to NOMP.
  - The winning heat-only path costs -0.006* on the official bank.
- **Bottom line:**
  - Fine-tuning buys real but small, replicated gains (+0.016 to +0.046 Pd) only under severe position error (sigma 0.2) and phase noise (20-30 deg). Even there, 41-82% of the oracle gap remains.
  - It costs about 0.006-0.012 Pd on ideal hardware, and there is no impairment-aware switch to avoid that cost.
  - It does not support "the network is needed" for M1, M3 or M4.
  - For M3 use IABC-v2b / EB-ML. For M4 use the known-codebook decoder.

## Caveats
- Every method is given the true L = 3.
- The best classical method is picked on the test bank.
- Candidate wins were found post hoc among 11 learned variants. Only fresh-seed replications are claimed.
- No classical decoder designed for M2/M6 was implemented:
  - for M2, joint position-error calibration;
  - for M6, a phase-noise-robust estimator such as per-measurement phase marginalisation.
  Such a decoder is the strongest baseline still missing.
- Training ran 3300 steps (61.7 min), not the planned ~75 min.
- Latency was not re-measured: same architecture, 191,702 params.


---

## SOURCE FILE: unfolded_v2/diag/REPORT.md
(original path: paper/evidence/deep_research/unfolded_v2/diag/REPORT.md)

# Headroom diagnostics for an unfolded decoder (unfolded_v2/diag)

Decoder family studied: decoders **unfolded from NOMP (Mamandipoor et al. 2016)**. Baselines: NOMP os4 rc3 (cached
NOMP_no_network) and the strongest classical setting NOMP os8 rc6. Pd = fraction of angle components with |err| <= 1 deg,
mean over SNR groups. Claims marked * have a 95% paired-bootstrap CI (2000 resamples within SNR groups, seed 0) excluding 0.
Ideal hardware, L = 3 unless stated. All numbers come from the scripts and logs in this folder.

Data used: official bank (8000 scenes) for task 1 and the task-3 ceiling; official 2000-scene subset (first 250 per SNR) plus a
fresh val bank (seed 71,000,000, 2000 scenes) and train bank (seed 70,000,000, 4000 scenes, used only to train the learned
selector); prior-violation banks nosep (no minimum separation, seed 9500) and sep10 (10 deg separation, seed 9501),
1000 scenes each at -10/-5/0/5 dB. Arrays in C:/Users/Milon/iabr_deep_research_cache/dr_cache/unfolded_v2/diag.

Min-separation rule (verified in dldoa_dataset_generation.generate_points, used by iabr2_sim.sample_paths): rejection sampling
of (AoD, AoA) uniform on [0,pi]^2 with Euclidean distance >= pi/6 (30 deg) between every pair. Official truth: min distance
30.01 deg, 0 violations. Gains CN(0,1/L) sorted strongest first (|x|^2 per slot 0.60/0.27/0.11 at high SNR).

## 1. NOMP failure anatomy (official bank, 8000 scenes; anatomy.py/.log/.json)

| SNR | Pd | scenes with 0/1/2/3 paths correct | wrong paths: small bias (<=3 deg) / outlier | missed path to spurious estimate, median [IQR] deg | wrong paths that are endfire u=+-pi mirrors | bad scenes where truth has LOWER residual (search loss) |
|---|---|---|---|---|---|---|
| -10 | 0.2618 | .618/.326/.054/.002 | 603 / 1957 | 60 [33, 92] | 0.018 | 0.000 |
| -5 | 0.5063 | .280/.433/.232/.055 | 778 / 1160 | 68 [34, 111] | 0.049 | 0.001 |
| 0 | 0.6907 | .103/.332/.405/.160 | 709 / 669 | 90 [35, 166] | 0.086 | 0.001 |
| 5 | 0.8198 | .014/.186/.436/.364 | 470 / 380 | 126 [49, 173] | 0.131 | 0.016 |
| 10 | 0.8993 | .007/.072/.338/.583 | 300 / 203 | 172 [70, 175] | 0.173 | 0.046 |
| 15 | 0.9448 | .000/.027/.238/.735 | 165 / 127 | 176 [171, 177] | 0.247 | 0.038 |
| 20 | 0.9662 | .001/.020/.133/.846 | 87 / 89 | 177 [174, 177] | 0.341 | 0.104 |
| 25 | 0.9758 | .000/.013/.098/.889 | 57 / 67 | 177 [171, 178] | 0.379 | 0.234 |

* Outliers are always "one path missed, one estimate placed elsewhere"; two estimates on one path occur 0-2 times per 1000
  scenes. At <= 0 dB the spurious estimate is a genuinely different location (median 60-90 deg away; 59% of wrong paths are
  > 1 DFT bin away in (u,v) at -10 dB). At >= 10 dB the missed-to-spurious distance is ~177 deg: the endfire alias u=+pi vs
  u=-pi (angle ~0 vs ~180 deg), where the two atoms are (almost) identical, an ambiguity no decoder can resolve from y.
* Small-bias errors (median 1.5-1.7 deg) concentrate near endfire at high SNR (endfire share of bias errors 0.82-0.97 at
  >= 10 dB vs 0.37 of all paths): a < 0.25-bin error in u becomes > 1 deg in angle there. A Bayesian endfire read-out (angle
  maximising the posterior mass of its +-1 deg window) changes nothing (nomp_ro -0.0001, n.s.).
* Objective-limited vs search loss: in scenes where NOMP gets < 3 paths, the true angles have a LOWER LS residual than the NOMP
  answer in 0-0.1% of scenes at <= 0 dB, 1.6-4.6% at 5-15 dB, 10-23% at 20-25 dB. The marginal likelihood (gains integrated
  under the true CN(0,1/L) prior) gives the same picture (0-0.3% at <= 0 dB). At low SNR NOMP does not lose the search: the
  objective prefers its wrong answer. Search loss exists only at high SNR, where little Pd is left.

## 2. Candidate-selection headroom (gen_cands.py, analyze.py, supp.py, oracle_decomp.py)

Pool per scene (all refined with the NOMP Newton + cyclic steps): NOMP os4rc3, NOMP os8rc6, 20 triples of the top-6 FFT peaks,
12 greedy branches, 9 support swaps of the NOMP answer, 16 prior-drawn random starts (59 legal candidates); on the official
subset also the CNN-heatmap decoder and 20 heat-peak triples (80 candidates). Pooled official subset + val, 4000 scenes, 59 candidates:

| selection rule | Pd | vs NOMP os4rc3 | vs NOMP os8rc6 |
|---|---|---|---|
| NOMP os4rc3 | 0.7585 | - | -0.0013* |
| NOMP os8rc6 (best classical) | 0.7597 | +0.0013* | - |
| ML over pool (min residual) | 0.7600 | +0.0015* | +0.0002 [-0.0004, +0.0008] |
| ML + min-sep rule | 0.7603 | +0.0018* | +0.0005 [-0.0008, +0.0018] |
| marginal lik. + posterior window mass, no sep | 0.7604 | +0.0020* | +0.0007 [-0.0001, +0.0015] |
| marginal lik. + mass + sep (mass_sep) | 0.7602 | +0.0017* | +0.0004 [-0.0009, +0.0017] |
| MBR / voting | 0.7597 | +0.0012 | -0.0001 |
| learned GBM selector (trained on 4000 train scenes; official subset / val) | 0.7558 / 0.7586 | -0.0007 / -0.0018 (n.s.) | - |
| **ORACLE pick (truth)** | 0.7872 | +0.0287* [+0.0265, +0.0311] | +0.0274* |
| oracle of {NOMP, swaps} / {NOMP, FFT triples} / {NOMP, branches} / {NOMP, random} | 0.7789 / 0.7791 / 0.7713 / 0.7648 | +0.020 / +0.021 / +0.013 / +0.006 | |
| oracle-seeded optimum (truth as start; reference) | 0.8261 | +0.0677* | +0.0664* |

With the 80-candidate pool including the CNN-heatmap families (official subset): oracle +0.0307*; the heat-map families add
only +0.002 oracle headroom; legal rules unchanged (+0.0025 to +0.0033* vs NOMP os4rc3, i.e. about os8rc6 level).

Where the oracle headroom lives (oracle_decomp.log): of the +0.0287, only **+0.0028** comes from candidates with a LOWER residual
than NOMP (search loss, reachable by a better optimiser or residual-based selection; located at 15-25 dB); **+0.0259 (90%)**
comes from candidates with a HIGHER residual (median marginal-likelihood rank of the winning candidate 17-23 of 59 at <= 0 dB):
selection luck under noise, identifiable only with the truth. Oracle gain per SNR: -10 dB +0.104, -5 +0.049, 0 +0.032,
5 +0.013, 10 +0.010, 15 +0.007, 20 +0.008, 25 +0.006.

## 3. Prior / Bayesian (MAP) headroom (map_decomp.py, analyze.py)

* NOMP answers violate the pi/6 rule in 19.2 / 10.8 / 5.6 / 2.0 % of scenes at -10/-5/0/5 dB (official subset); 67% of the
  scenes a MAP rule repairs had a violating NOMP answer.
* Ceiling (official 8000): choosing between NOMP and the truth-seeded optimum by MAP (marginal likelihood + uniform-angle
  Jacobian + separation rule) gives +0.0175 [+0.0156, +0.0194]* (-10 dB 0.2618 -> 0.3243); by residual only +0.0051*.
  The prior explains ~1/4 of the oracle-seeded gap (+0.068), but only when a candidate near the truth is already available.
* Legal (candidate pool): adding the separation rule to ML gives +0.0003 (0.7600 -> 0.7603, n.s.); the gain prior (marginal
  likelihood) adds nothing over the residual; the uniform-angle Jacobian (mapU) hurts slightly.
* Prior violated: on nosep / sep10 every sep-aware rule LOSES -0.031* / -0.029* vs NOMP (ml_sep 0.5375 vs 0.5687;
  0.5448 vs 0.5738); the learned selector (trained under the prior) loses -0.018* / -0.020*; prior-free rules (ML, mass_nosep)
  stay at +0.000 to +0.002 (n.s.). Any gain built on the min-separation rule is a benchmark-prior exploit and is fragile.

## 4. Low-SNR posterior-mean / voting (supp.py; pooled 500 scenes per SNR)

| SNR | NOMP | ML pool | mass_sep | mass_nosep | MBR vote | posterior mean | oracle |
|---|---|---|---|---|---|---|---|
| -10 | 0.2680 | +0.0014 | **+0.0070*** [+0.0010, +0.0130] | +0.0051* | +0.0056 | +0.0064* | +0.104 |
| -5 | 0.5130 | -0.0003 | +0.0009 | -0.0003 | +0.0002 | +0.0006 | +0.049 |
| 0 | 0.7040 | -0.0013 | -0.0023 | -0.0020 | -0.0017 | -0.0023 | +0.032 |

Approximate MMSE / posterior-mode decisions help only at -10 dB (+0.5 to +0.7 points, partly from the separation prior) and not
at -5 or 0 dB; they are ~15x smaller than the oracle gap.

## 5. Adaptivity headroom (configs.py, adapt.py; official subset; grid os{2,4,8,16} x rc{1,3,6} x self-cal{off,on})

| rule | Pd | vs NOMP os4rc3 |
|---|---|---|
| best single config chosen on val (os8 rc6, self-cal off) | 0.7582 | +0.0016* |
| per-true-SNR config chosen on val | 0.7559 | -0.0006 (n.s.) |
| per-estimated-SNR config chosen on val (residual-based SNR estimate hits the right 5 dB bucket in 100%) | 0.7559 | -0.0006 (n.s.) |
| per-SNR ORACLE config | 0.7588 | +0.0022* (+0.0006 over the best fixed config) |
| per-scene min-residual config | 0.7582 | +0.0017* |
| per-scene ORACLE config | 0.7631 | +0.0066* |

Self-calibration never helps on ideal hardware (on vs off: -0.001 to -0.002 for every os/rc). SNR adaptation of decoder settings
has essentially no headroom (+0.0006 oracle over the best fixed config); the per-scene oracle (+0.0066) is again mostly noise luck.

## Verdict: which mechanisms could beat NOMP by a significant margin on the official benchmark?

* **No tested legal mechanism beats the best classical setting (NOMP os8 rc6)**: every legal rule is within +0.0008 of it,
  all n.s. Against NOMP os4rc3 they give +0.0015 to +0.0020*, the same as simply running os8 rc6.
* Truth-based headrooms are large (candidate oracle +0.027, oracle-seeded +0.068), but ~90% of them sit in candidates that the
  likelihood ranks worse than the NOMP answer. A selector or unfolded step rule that only sees y and the benchmark prior cannot
  reach them: the Bayes-type decisions here (marginal likelihood, posterior window mass, MBR vote, posterior mean) use the exact
  generative model and still gain at most +0.002 overall, and a learned selector gains nothing.
* Small genuine headrooms: (a) high-SNR search loss (+0.003 oracle, residual-detectable, 15-25 dB; ML over the pool already
  captures it); (b) the -10 dB posterior-mass decision (+0.007*); (c) the min-separation prior (+0.0003 legal, +0.0175 only with a
  truth-near candidate), a benchmark-prior exploit that costs -0.03* when the rule is violated.
* Not worth pursuing on ideal hardware: SNR-adaptive settings (+0.0006 oracle), self-calibration, endfire read-out, learned
  candidate selection, low-SNR averaging above -10 dB.
* Where real headroom exists (earlier verified work, not re-run here): hardware-impaired data (1-2-bit ADC), where ML from the
  true angles is +0.05 to +0.09 above the best classical method and a 5 dB assumed-SNR mismatch costs 0.04-0.07. That is the
  place for an unfolded quantisation-aware ML refinement with learned noise-level adaptation.

## Files / provenance

probe.py/.log (noise scale, prior checks, timings); anatomy.py/.log/.json (task 1, 8000 scenes); map_decomp.py/.log/.json
(task-3 ceiling); make_banks.py/.log, make_stress.py/.log (fresh banks); gen_cands.py + gen_cands*.log (pools); analyze.py/.log/.json
(tasks 2-4 per bank, incl. learned selector and nosep/sep10); supp.py/.log/.json (pooled 4000 scenes, vs os8rc6, low-SNR CIs);
oracle_decomp.py/.log/.json; configs.py + configs_*.log, adapt.py/.log/.json (task 5); ../lit/oracle_select.py/.log/.json
(method-level oracle over cached decoders: {NOMP, heat, dual, U-Net, net-only} 0.7904 vs NOMP 0.7581); make_diag.py -> diag.json
(merged summary). check_vmatch.py/.log verifies that the vectorised metric matching equals the official matching (0 mismatches).
Runs used 2 threads, chunks <= 400 scenes, one process at a time. Free RAM stayed at ~0.8 GB throughout because of desktop
applications (no other heavy job was running); these jobs peak well below that, so they were run anyway. Fix applied on resume:
two print statements in analyze.py had a literal line break inside a string (syntax error); fixed before running.