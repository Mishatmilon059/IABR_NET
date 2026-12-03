# Low-resolution ADC results (1-4 bits, unknown SNR) and ADC fine-tuning

Fresh-scene tests at 1, 2, 3 and 4 bits with known/unknown noise level, the ADC fine-tuning stage and its adversarial verdict.


---

## SOURCE FILE: adc_bits_test/SUMMARY.md
(original path: paper/evidence/adc_bits_test/SUMMARY.md)

# SUMMARY: pooled unknown-SNR Pd (paper-style; strict is identical, no dropped scenes), 450 fresh scenes per bit depth (150 at each of 0/10/20 dB, seeds 14000/14010/14020), L=3, peak-AGC ADC, ideal hardware

| method | 1 bit | 2 bits | 3 bits | 4 bits |
|---|---|---|---|---|
| NOMP | 0.192 | 0.329 | 0.566 | 0.753 |
| consistent NOMP | 0.235 | 0.438 | 0.656 | 0.780 |
| CNN read-out | 0.343 | 0.528 | 0.588 | 0.556 |
| ML known sigma | 0.438 | 0.617 | 0.743 | 0.819 |
| ML snr+5 | 0.402 | 0.550 | 0.687 | 0.789 |
| ML snr-5 | 0.403 | 0.550 | 0.696 | 0.789 |
| ML nominal 10dB | 0.389 | 0.508 | 0.659 | 0.775 |
| ML joint sigma | 0.410 | 0.570 | 0.730 | 0.809 |
| hybrid known sigma | 0.456 | 0.615 | 0.739 | 0.810 |
| hybrid snr+5 | 0.421 | 0.554 | 0.688 | 0.781 |
| hybrid snr-5 | 0.422 | 0.557 | 0.696 | 0.784 |
| hybrid nominal 10dB | 0.403 | 0.514 | 0.662 | 0.769 |
| hybrid joint sigma | 0.428 | 0.576 | 0.725 | 0.803 |

Pd loss when the assumed noise level is wrong (ML known sigma minus variant, pooled; positive = loss):

| variant | 1 bit | 2 bits | 3 bits | 4 bits |
|---|---|---|---|---|
| ML snr+5 | +0.036 | +0.066 | +0.055 | +0.029 |
| ML snr-5 | +0.035 | +0.066 | +0.046 | +0.030 |
| ML nominal 10dB | +0.049 | +0.109 | +0.084 | +0.044 |
| ML joint sigma | +0.028 | +0.046 | +0.013 | +0.009 |

Best method per bit depth (point estimate): 1 bit: hybrid known sigma 0.456; 2 bit: ML known sigma 0.617; 3 bit: ML known sigma 0.743; 4 bit: ML known sigma 0.819

## Reading
- CNN read-out beats NOMP only at 1-2 bits (+0.151*, +0.199*), ties at 3 bits (+0.022 n.s.) and loses at 4 bits (-0.196*). It is below quantiser ML with known sigma at every bit depth (-0.095*, -0.089*, -0.154*, -0.262*).
- Against SNR-blind ML (fixed 10 dB) the CNN read-out is worse at 1 bit (-0.046*), equal at 2 bits (+0.020, n.s.), worse at 3-4 bits: "network needs no noise level" helps only at ~2 bits.
- Hybrid (ML from CNN seeds) helps at 1 bit (+0.014 to +0.019* over matching ML), is neutral at 2-3 bits, and slightly hurts at 4 bits (-0.005 to -0.009*). 3-4 bits favour the classical decoder, as expected.


---

## SOURCE FILE: adc_bits_test/RESULT_b1.md
(original path: paper/evidence/adc_bits_test/RESULT_b1.md)

# RESULT 1-bit ADC (peak AGC, L=3, ideal hardware)

Fresh scenes seeds 14000/14010/14020 (0/10/20 dB), 150 scenes per cell, same scenes for all methods. Pd = paper-style Pd (|err| <= 1 deg). Script: adc_bits.py, analyze.py.

## Per-SNR Pd (paper-style)

| method | 0 dB | 10 dB | 20 dB |
|---|---|---|---|
| NOMP | 0.169 | 0.218 | 0.189 |
| consistent NOMP | 0.214 | 0.291 | 0.200 |
| CNN read-out | 0.232 | 0.416 | 0.382 |
| ML known sigma | 0.281 | 0.480 | 0.553 |
| ML snr+5 | 0.267 | 0.433 | 0.506 |
| ML snr-5 | 0.227 | 0.460 | 0.523 |
| ML nominal 10dB | 0.243 | 0.480 | 0.444 |
| ML joint sigma | 0.243 | 0.473 | 0.514 |
| hybrid known sigma | 0.279 | 0.490 | 0.600 |
| hybrid snr+5 | 0.269 | 0.439 | 0.556 |
| hybrid snr-5 | 0.228 | 0.464 | 0.573 |
| hybrid nominal 10dB | 0.251 | 0.490 | 0.469 |
| hybrid joint sigma | 0.254 | 0.476 | 0.554 |

## Pooled unknown-SNR (all 450 scenes; paired bootstrap 95% CI, 2000 resamples, seed 0, stratified by SNR)

| method | Pd paper [95% CI] | Pd strict [95% CI] |
|---|---|---|
| NOMP | 0.192 [0.176,0.208] | 0.192 [0.176,0.208] |
| consistent NOMP | 0.235 [0.219,0.252] | 0.235 [0.219,0.252] |
| CNN read-out | 0.343 [0.324,0.363] | 0.343 [0.324,0.363] |
| ML known sigma | 0.438 [0.416,0.459] | 0.438 [0.416,0.459] |
| ML snr+5 | 0.402 [0.382,0.422] | 0.402 [0.382,0.422] |
| ML snr-5 | 0.403 [0.383,0.423] | 0.403 [0.383,0.423] |
| ML nominal 10dB | 0.389 [0.371,0.410] | 0.389 [0.371,0.410] |
| ML joint sigma | 0.410 [0.389,0.431] | 0.410 [0.389,0.431] |
| hybrid known sigma | 0.456 [0.435,0.477] | 0.456 [0.435,0.477] |
| hybrid snr+5 | 0.421 [0.402,0.441] | 0.421 [0.402,0.441] |
| hybrid snr-5 | 0.422 [0.402,0.441] | 0.422 [0.402,0.441] |
| hybrid nominal 10dB | 0.403 [0.385,0.422] | 0.403 [0.385,0.422] |
| hybrid joint sigma | 0.428 [0.409,0.449] | 0.428 [0.409,0.449] |

## Paired differences (pooled; * = CI excludes 0)

| a - b | paper | strict |
|---|---|---|
| CNN read-out - NOMP | +0.151 [+0.132,+0.171]* | +0.151 [+0.132,+0.171]* |
| hybrid known sigma - ML known sigma | +0.018 [+0.006,+0.030]* | +0.018 [+0.006,+0.030]* |
| hybrid nominal 10dB - ML known sigma | -0.035 [-0.053,-0.017]* | -0.035 [-0.053,-0.017]* |
| hybrid nominal 10dB - ML nominal 10dB | +0.014 [+0.003,+0.026]* | +0.014 [+0.003,+0.026]* |
| hybrid joint sigma - ML known sigma | -0.010 [-0.026,+0.007] | -0.010 [-0.026,+0.007] |
| hybrid joint sigma - ML joint sigma | +0.018 [+0.006,+0.030]* | +0.018 [+0.006,+0.030]* |
| hybrid snr+5 - ML snr+5 | +0.019 [+0.009,+0.031]* | +0.019 [+0.009,+0.031]* |
| hybrid snr-5 - ML snr-5 | +0.019 [+0.007,+0.030]* | +0.019 [+0.007,+0.030]* |
| ML snr+5 - ML known sigma | -0.036 [-0.049,-0.024]* | -0.036 [-0.049,-0.024]* |
| ML snr-5 - ML known sigma | -0.035 [-0.048,-0.021]* | -0.035 [-0.048,-0.021]* |
| ML nominal 10dB - ML known sigma | -0.049 [-0.064,-0.033]* | -0.049 [-0.064,-0.033]* |
| ML joint sigma - ML known sigma | -0.028 [-0.041,-0.013]* | -0.028 [-0.041,-0.013]* |
| CNN read-out - ML known sigma | -0.095 [-0.116,-0.073]* | -0.095 [-0.116,-0.073]* |
| CNN read-out - ML nominal 10dB | -0.046 [-0.066,-0.026]* | -0.046 [-0.066,-0.026]* |
| hybrid nominal 10dB - CNN read-out | +0.060 [+0.041,+0.080]* | +0.060 [+0.041,+0.080]* |

## Latency (seconds per scene, 1 thread, 12 scenes at 10 dB, batch of 12)

| item | s/scene |
|---|---|
| NOMP | 0.0024 |
| consistent NOMP | 0.0298 |
| CNN read-out | 0.0062 |
| ML starts only (13, no EM) | 0.0677 |
| ML starts only (13 + EM) | 0.1136 |
| ML known sigma LM only | 0.1420 |
| ML wrong/fixed sigma LM only (13 starts) | 0.1438 |
| hybrid LM only (CNN seeds) | 0.0116 |
| ML known sigma TOTAL | 0.2556 |
| ML wrong/fixed sigma TOTAL | 0.2116 |
| hybrid TOTAL (CNN + one LM) | 0.0177 |

## Reading (plain English)
- 1 bit: the CNN read-out beats NOMP by +0.151* but stays 0.095* below quantiser ML with the true noise level, and 0.046* below ML that simply assumes a fixed 10 dB: the network alone does NOT beat noise-blind ML here.
- Wrong or unknown noise level costs ML 0.028-0.049 pooled Pd (all significant); the hybrid (ML started from CNN seeds) wins +0.014 to +0.019* over ML under the same wrong/unknown assumption, but hybrid with fixed 10 dB is still 0.035* below ML with known sigma.
- Strict Pd equals paper-style Pd in every method (no scene returned fewer than 3 paths, so no 'dropped' scenes).


---

## SOURCE FILE: adc_bits_test/RESULT_b2.md
(original path: paper/evidence/adc_bits_test/RESULT_b2.md)

# RESULT 2-bit ADC (peak AGC, L=3, ideal hardware)

Fresh scenes seeds 14000/14010/14020 (0/10/20 dB), 150 scenes per cell, same scenes for all methods. Pd = paper-style Pd (|err| <= 1 deg). Script: adc_bits.py, analyze.py.

## Per-SNR Pd (paper-style)

| method | 0 dB | 10 dB | 20 dB |
|---|---|---|---|
| NOMP | 0.387 | 0.343 | 0.258 |
| consistent NOMP | 0.422 | 0.529 | 0.362 |
| CNN read-out | 0.451 | 0.583 | 0.550 |
| ML known sigma | 0.478 | 0.661 | 0.711 |
| ML snr+5 | 0.440 | 0.578 | 0.633 |
| ML snr-5 | 0.428 | 0.586 | 0.638 |
| ML nominal 10dB | 0.356 | 0.661 | 0.507 |
| ML joint sigma | 0.441 | 0.618 | 0.652 |
| hybrid known sigma | 0.482 | 0.649 | 0.713 |
| hybrid snr+5 | 0.443 | 0.574 | 0.643 |
| hybrid snr-5 | 0.427 | 0.582 | 0.661 |
| hybrid nominal 10dB | 0.361 | 0.649 | 0.532 |
| hybrid joint sigma | 0.429 | 0.621 | 0.677 |

## Pooled unknown-SNR (all 450 scenes; paired bootstrap 95% CI, 2000 resamples, seed 0, stratified by SNR)

| method | Pd paper [95% CI] | Pd strict [95% CI] |
|---|---|---|
| NOMP | 0.329 [0.310,0.350] | 0.329 [0.310,0.350] |
| consistent NOMP | 0.438 [0.416,0.460] | 0.438 [0.416,0.460] |
| CNN read-out | 0.528 [0.507,0.548] | 0.528 [0.507,0.548] |
| ML known sigma | 0.617 [0.596,0.637] | 0.617 [0.596,0.637] |
| ML snr+5 | 0.550 [0.529,0.569] | 0.550 [0.529,0.569] |
| ML snr-5 | 0.550 [0.529,0.570] | 0.550 [0.529,0.570] |
| ML nominal 10dB | 0.508 [0.488,0.528] | 0.508 [0.488,0.528] |
| ML joint sigma | 0.570 [0.549,0.591] | 0.570 [0.549,0.591] |
| hybrid known sigma | 0.615 [0.593,0.636] | 0.615 [0.593,0.636] |
| hybrid snr+5 | 0.554 [0.533,0.573] | 0.554 [0.533,0.573] |
| hybrid snr-5 | 0.557 [0.537,0.576] | 0.557 [0.537,0.576] |
| hybrid nominal 10dB | 0.514 [0.494,0.534] | 0.514 [0.494,0.534] |
| hybrid joint sigma | 0.576 [0.555,0.596] | 0.576 [0.555,0.596] |

## Paired differences (pooled; * = CI excludes 0)

| a - b | paper | strict |
|---|---|---|
| CNN read-out - NOMP | +0.199 [+0.178,+0.220]* | +0.199 [+0.178,+0.220]* |
| hybrid known sigma - ML known sigma | -0.002 [-0.010,+0.006] | -0.002 [-0.010,+0.006] |
| hybrid nominal 10dB - ML known sigma | -0.103 [-0.121,-0.084]* | -0.103 [-0.121,-0.084]* |
| hybrid nominal 10dB - ML nominal 10dB | +0.006 [-0.001,+0.015] | +0.006 [-0.001,+0.015] |
| hybrid joint sigma - ML known sigma | -0.041 [-0.057,-0.025]* | -0.041 [-0.057,-0.025]* |
| hybrid joint sigma - ML joint sigma | +0.005 [-0.006,+0.018] | +0.005 [-0.006,+0.018] |
| hybrid snr+5 - ML snr+5 | +0.003 [-0.004,+0.011] | +0.003 [-0.004,+0.011] |
| hybrid snr-5 - ML snr-5 | +0.006 [-0.001,+0.014] | +0.006 [-0.001,+0.014] |
| ML snr+5 - ML known sigma | -0.066 [-0.081,-0.051]* | -0.066 [-0.081,-0.051]* |
| ML snr-5 - ML known sigma | -0.066 [-0.083,-0.050]* | -0.066 [-0.083,-0.050]* |
| ML nominal 10dB - ML known sigma | -0.109 [-0.126,-0.092]* | -0.109 [-0.126,-0.092]* |
| ML joint sigma - ML known sigma | -0.046 [-0.062,-0.031]* | -0.046 [-0.062,-0.031]* |
| CNN read-out - ML known sigma | -0.089 [-0.108,-0.068]* | -0.089 [-0.108,-0.068]* |
| CNN read-out - ML nominal 10dB | +0.020 [-0.000,+0.041] | +0.020 [-0.000,+0.041] |
| hybrid nominal 10dB - CNN read-out | -0.014 [-0.033,+0.005] | -0.014 [-0.033,+0.005] |

## Latency (seconds per scene, 1 thread, 12 scenes at 10 dB, batch of 12)

| item | s/scene |
|---|---|
| NOMP | 0.0021 |
| consistent NOMP | 0.0388 |
| CNN read-out | 0.0040 |
| ML starts only (13, no EM) | 0.0860 |
| ML starts only (13 + EM) | 0.1430 |
| ML known sigma LM only | 0.1617 |
| ML wrong/fixed sigma LM only (13 starts) | 0.1344 |
| hybrid LM only (CNN seeds) | 0.0152 |
| ML known sigma TOTAL | 0.3047 |
| ML wrong/fixed sigma TOTAL | 0.2204 |
| hybrid TOTAL (CNN + one LM) | 0.0192 |

## Reading (plain English)
- 2 bits: CNN read-out beats NOMP by +0.199* and is 0.089* below ML with known noise level, but is level with the SNR-blind fixed-10 dB ML (+0.020, CI [-0.000,+0.041], not significant). It needs no noise level; ML loses 0.046-0.109* without it.
- Hybrid with known sigma equals ML (-0.002, n.s.); under wrong/unknown sigma the hybrid is only +0.003 to +0.006 better than the matching ML (all n.s.). Hybrid with fixed 10 dB is 0.103* below ML with the true level.
- Strict Pd equals paper-style Pd (no dropped scenes).


---

## SOURCE FILE: adc_bits_test/RESULT_b3.md
(original path: paper/evidence/adc_bits_test/RESULT_b3.md)

# RESULT 3-bit ADC (peak AGC, L=3, ideal hardware)

Fresh scenes seeds 14000/14010/14020 (0/10/20 dB), 150 scenes per cell, same scenes for all methods. Pd = paper-style Pd (|err| <= 1 deg). Script: adc_bits.py, analyze.py.

## Per-SNR Pd (paper-style)

| method | 0 dB | 10 dB | 20 dB |
|---|---|---|---|
| NOMP | 0.621 | 0.609 | 0.469 |
| consistent NOMP | 0.569 | 0.739 | 0.660 |
| CNN read-out | 0.556 | 0.591 | 0.618 |
| ML known sigma | 0.629 | 0.781 | 0.818 |
| ML snr+5 | 0.618 | 0.710 | 0.734 |
| ML snr-5 | 0.619 | 0.719 | 0.751 |
| ML nominal 10dB | 0.554 | 0.781 | 0.641 |
| ML joint sigma | 0.628 | 0.760 | 0.801 |
| hybrid known sigma | 0.626 | 0.771 | 0.821 |
| hybrid snr+5 | 0.607 | 0.713 | 0.744 |
| hybrid snr-5 | 0.617 | 0.716 | 0.757 |
| hybrid nominal 10dB | 0.557 | 0.771 | 0.658 |
| hybrid joint sigma | 0.621 | 0.752 | 0.801 |

## Pooled unknown-SNR (all 450 scenes; paired bootstrap 95% CI, 2000 resamples, seed 0, stratified by SNR)

| method | Pd paper [95% CI] | Pd strict [95% CI] |
|---|---|---|
| NOMP | 0.566 [0.543,0.588] | 0.566 [0.543,0.588] |
| consistent NOMP | 0.656 [0.635,0.676] | 0.656 [0.635,0.676] |
| CNN read-out | 0.588 [0.567,0.609] | 0.588 [0.567,0.609] |
| ML known sigma | 0.743 [0.723,0.762] | 0.743 [0.723,0.762] |
| ML snr+5 | 0.687 [0.666,0.708] | 0.687 [0.666,0.708] |
| ML snr-5 | 0.696 [0.677,0.716] | 0.696 [0.677,0.716] |
| ML nominal 10dB | 0.659 [0.640,0.678] | 0.659 [0.640,0.678] |
| ML joint sigma | 0.730 [0.710,0.750] | 0.730 [0.710,0.750] |
| hybrid known sigma | 0.739 [0.720,0.759] | 0.739 [0.720,0.759] |
| hybrid snr+5 | 0.688 [0.669,0.709] | 0.688 [0.669,0.709] |
| hybrid snr-5 | 0.696 [0.677,0.716] | 0.696 [0.677,0.716] |
| hybrid nominal 10dB | 0.662 [0.642,0.681] | 0.662 [0.642,0.681] |
| hybrid joint sigma | 0.725 [0.705,0.745] | 0.725 [0.705,0.745] |

## Paired differences (pooled; * = CI excludes 0)

| a - b | paper | strict |
|---|---|---|
| CNN read-out - NOMP | +0.022 [-0.001,+0.044] | +0.022 [-0.001,+0.044] |
| hybrid known sigma - ML known sigma | -0.003 [-0.010,+0.003] | -0.003 [-0.010,+0.003] |
| hybrid nominal 10dB - ML known sigma | -0.081 [-0.096,-0.066]* | -0.081 [-0.096,-0.066]* |
| hybrid nominal 10dB - ML nominal 10dB | +0.003 [-0.004,+0.010] | +0.003 [-0.004,+0.010] |
| hybrid joint sigma - ML known sigma | -0.018 [-0.030,-0.007]* | -0.018 [-0.030,-0.007]* |
| hybrid joint sigma - ML joint sigma | -0.005 [-0.013,+0.003] | -0.005 [-0.013,+0.003] |
| hybrid snr+5 - ML snr+5 | +0.001 [-0.006,+0.007] | +0.001 [-0.006,+0.007] |
| hybrid snr-5 - ML snr-5 | +0.000 [-0.006,+0.006] | +0.000 [-0.006,+0.006] |
| ML snr+5 - ML known sigma | -0.055 [-0.070,-0.041]* | -0.055 [-0.070,-0.041]* |
| ML snr-5 - ML known sigma | -0.046 [-0.058,-0.035]* | -0.046 [-0.058,-0.035]* |
| ML nominal 10dB - ML known sigma | -0.084 [-0.098,-0.069]* | -0.084 [-0.098,-0.069]* |
| ML joint sigma - ML known sigma | -0.013 [-0.023,-0.004]* | -0.013 [-0.023,-0.004]* |
| CNN read-out - ML known sigma | -0.154 [-0.175,-0.135]* | -0.154 [-0.175,-0.135]* |
| CNN read-out - ML nominal 10dB | -0.071 [-0.090,-0.052]* | -0.071 [-0.090,-0.052]* |
| hybrid nominal 10dB - CNN read-out | +0.074 [+0.055,+0.092]* | +0.074 [+0.055,+0.092]* |

## Latency (seconds per scene, 1 thread, 12 scenes at 10 dB, batch of 12)

| item | s/scene |
|---|---|
| NOMP | 0.0104 |
| consistent NOMP | 0.0486 |
| CNN read-out | 0.0049 |
| ML starts only (13, no EM) | 0.1128 |
| ML starts only (13 + EM) | 0.1887 |
| ML known sigma LM only | 0.2608 |
| ML wrong/fixed sigma LM only (13 starts) | 0.2056 |
| hybrid LM only (CNN seeds) | 0.0319 |
| ML known sigma TOTAL | 0.4495 |
| ML wrong/fixed sigma TOTAL | 0.3184 |
| hybrid TOTAL (CNN + one LM) | 0.0368 |

## Reading (plain English)
- 3 bits: as expected the classical side wins. The CNN read-out is only +0.022 over NOMP (n.s.) and below consistent NOMP (0.588 vs 0.656), 0.154* below ML with known sigma and 0.071* below even the fixed-10 dB ML.
- ML needs a noise level (wrong by 5 dB: -0.046 to -0.055*; fixed 10 dB: -0.084*) but the joint-sigma ML recovers most of it (-0.013*). The hybrid is indistinguishable from the matching ML in every arm (|diff| <= 0.005, n.s.), so the CNN seed adds nothing at 3 bits.
- Strict Pd equals paper-style Pd (no dropped scenes).


---

## SOURCE FILE: adc_bits_test/RESULT_b4.md
(original path: paper/evidence/adc_bits_test/RESULT_b4.md)

# RESULT 4-bit ADC (peak AGC, L=3, ideal hardware)

Fresh scenes seeds 14000/14010/14020 (0/10/20 dB), 150 scenes per cell, same scenes for all methods. Pd = paper-style Pd (|err| <= 1 deg). Script: adc_bits.py, analyze.py.

## Per-SNR Pd (paper-style)

| method | 0 dB | 10 dB | 20 dB |
|---|---|---|---|
| NOMP | 0.700 | 0.823 | 0.734 |
| consistent NOMP | 0.687 | 0.803 | 0.849 |
| CNN read-out | 0.577 | 0.553 | 0.539 |
| ML known sigma | 0.703 | 0.853 | 0.899 |
| ML snr+5 | 0.704 | 0.816 | 0.848 |
| ML snr-5 | 0.699 | 0.833 | 0.834 |
| ML nominal 10dB | 0.692 | 0.853 | 0.779 |
| ML joint sigma | 0.702 | 0.839 | 0.887 |
| hybrid known sigma | 0.696 | 0.841 | 0.893 |
| hybrid snr+5 | 0.696 | 0.804 | 0.842 |
| hybrid snr-5 | 0.692 | 0.826 | 0.833 |
| hybrid nominal 10dB | 0.682 | 0.841 | 0.783 |
| hybrid joint sigma | 0.694 | 0.831 | 0.882 |

## Pooled unknown-SNR (all 450 scenes; paired bootstrap 95% CI, 2000 resamples, seed 0, stratified by SNR)

| method | Pd paper [95% CI] | Pd strict [95% CI] |
|---|---|---|
| NOMP | 0.753 [0.732,0.771] | 0.753 [0.732,0.771] |
| consistent NOMP | 0.780 [0.759,0.798] | 0.780 [0.759,0.798] |
| CNN read-out | 0.556 [0.536,0.576] | 0.556 [0.536,0.576] |
| ML known sigma | 0.819 [0.800,0.837] | 0.819 [0.800,0.837] |
| ML snr+5 | 0.789 [0.769,0.808] | 0.789 [0.769,0.808] |
| ML snr-5 | 0.789 [0.769,0.807] | 0.789 [0.769,0.807] |
| ML nominal 10dB | 0.775 [0.754,0.794] | 0.775 [0.754,0.794] |
| ML joint sigma | 0.809 [0.791,0.829] | 0.809 [0.791,0.829] |
| hybrid known sigma | 0.810 [0.791,0.830] | 0.810 [0.791,0.830] |
| hybrid snr+5 | 0.781 [0.760,0.801] | 0.781 [0.760,0.801] |
| hybrid snr-5 | 0.784 [0.764,0.803] | 0.784 [0.764,0.803] |
| hybrid nominal 10dB | 0.769 [0.748,0.788] | 0.769 [0.748,0.788] |
| hybrid joint sigma | 0.803 [0.783,0.821] | 0.803 [0.783,0.821] |

## Paired differences (pooled; * = CI excludes 0)

| a - b | paper | strict |
|---|---|---|
| CNN read-out - NOMP | -0.196 [-0.218,-0.174]* | -0.196 [-0.218,-0.174]* |
| hybrid known sigma - ML known sigma | -0.009 [-0.015,-0.003]* | -0.009 [-0.015,-0.003]* |
| hybrid nominal 10dB - ML known sigma | -0.050 [-0.060,-0.039]* | -0.050 [-0.060,-0.039]* |
| hybrid nominal 10dB - ML nominal 10dB | -0.006 [-0.013,+0.000] | -0.006 [-0.013,+0.000] |
| hybrid joint sigma - ML known sigma | -0.016 [-0.024,-0.009]* | -0.016 [-0.024,-0.009]* |
| hybrid joint sigma - ML joint sigma | -0.007 [-0.013,-0.000]* | -0.007 [-0.013,-0.000]* |
| hybrid snr+5 - ML snr+5 | -0.009 [-0.014,-0.003]* | -0.009 [-0.014,-0.003]* |
| hybrid snr-5 - ML snr-5 | -0.005 [-0.011,-0.001]* | -0.005 [-0.011,-0.001]* |
| ML snr+5 - ML known sigma | -0.029 [-0.039,-0.020]* | -0.029 [-0.039,-0.020]* |
| ML snr-5 - ML known sigma | -0.030 [-0.039,-0.021]* | -0.030 [-0.039,-0.021]* |
| ML nominal 10dB - ML known sigma | -0.044 [-0.054,-0.033]* | -0.044 [-0.054,-0.033]* |
| ML joint sigma - ML known sigma | -0.009 [-0.014,-0.004]* | -0.009 [-0.014,-0.004]* |
| CNN read-out - ML known sigma | -0.262 [-0.283,-0.242]* | -0.262 [-0.283,-0.242]* |
| CNN read-out - ML nominal 10dB | -0.219 [-0.241,-0.197]* | -0.219 [-0.241,-0.197]* |
| hybrid nominal 10dB - CNN read-out | +0.213 [+0.192,+0.234]* | +0.213 [+0.192,+0.234]* |

## Latency (seconds per scene, 1 thread, 12 scenes at 10 dB, batch of 12)

| item | s/scene |
|---|---|
| NOMP | 0.0025 |
| consistent NOMP | 0.0308 |
| CNN read-out | 0.0041 |
| ML starts only (13, no EM) | 0.0693 |
| ML starts only (13 + EM) | 0.1383 |
| ML known sigma LM only | 0.1458 |
| ML wrong/fixed sigma LM only (13 starts) | 0.1411 |
| hybrid LM only (CNN seeds) | 0.0146 |
| ML known sigma TOTAL | 0.2841 |
| ML wrong/fixed sigma TOTAL | 0.2104 |
| hybrid TOTAL (CNN + one LM) | 0.0188 |

## Reading (plain English)
- 4 bits: the classical decoder clearly wins. The CNN read-out (fine-tuned) is 0.196* BELOW plain NOMP (0.556 vs 0.753) and 0.262* below ML with known sigma; the network is not competitive here.
- Wrong/unknown noise level costs ML only 0.009-0.044* at 4 bits (joint-sigma ML loses just 0.009*), so the "network needs no noise level" argument is weak at 4 bits.
- Hybrid is slightly worse than the matching ML (-0.005 to -0.009*), so the CNN seed does not help. Strict Pd equals paper-style Pd (no dropped scenes).


---

## SOURCE FILE: finetune/adc/REPORT.md
(original path: paper/evidence/deep_research/finetune/adc/REPORT.md)

# Can a CNN fine-tuned on low-resolution-ADC data give the decoder better starting points than NOMP? (finetune/adc)

Folder: `D:/ai_ml_project/paper/evidence/deep_research/finetune/adc`. Every number below is printed in a log in this folder
(`diag.log`, `diag2.log`, `train.log`, `eval_{m5,fresh,clean,official}.log`, `supp_{m5,fresh,clean,official}.log`, `latency.log`,
`report.log`); `results.json` collects all of them. Figures: `fig_adc.png` (Pd vs ADC bits), `fig_train.png` (loss curve).

## Short answer

* **No, not as "better starting points".** Feeding the fine-tuned CNN's heatmap (or its corrected channel) into the physics decoder
  (Newton + cyclic least squares, +self-calibration) gives the same Pd as NOMP within about 0.01 in 6 of 8 cells; the exceptions are
  b = 2 and 1 at 15 dB (FT heat+SC 0.281 / 0.225 vs NOMP 0.263 / 0.179), where it still loses to (b2) or only ties (b1) the best classical method. The reason is that with a coarse ADC the **LS objective itself is biased**. The
  oracle-seeded "+0.40 gap" is not search loss: the oracle solution has a *lower* LS residual than NOMP's in only 0.4% (b1, 15 dB) /
  1.2% (b1, 0 dB) of scenes, and LS refinement *moves ideal seeds away from the truth* (ideal 64-grid seeds: 0.658 Pd without
  refinement, 0.430 after Newton/cyclic, b1 15 dB). A better seed is pulled back to the same biased optimum.
* **Yes, as a direct estimator at 1-2 bit.** The fine-tuned network read out *without* the physics decoder (heatmap peaks + parabolic
  interpolation) beats every classical baseline (11 methods + 2 hybrids; best chosen per cell on the test bank itself) at
  b = 2 and b = 1 at 15 dB by +0.13 to +0.18 Pd, and at b = 2 at 0 dB by +0.016 to +0.025; all replicated on fresh seeds (1000 scenes
  per cell), all 95% CIs exclude 0. The original CNN read the same way does not (0.18-0.25), so the gain comes from fine-tuning.
  At b = 1 / 0 dB the margin is not significant on the stress bank (+0.004 [-0.010, +0.018]) and is only borderline on the fresh bank (+0.012 [+0.001, +0.022]).
* **It loses at 3-4 bit and without ADC** (-0.08 to -0.32 Pd; the network-only read-out is limited to about 0.45-0.61). A receiver
  knows its own ADC resolution, so the usable system is a **bit-aware switch**: use the network-only read-out when b <= 2, the classical
  decoder otherwise. The classical choice is the quantisation-consistent NOMP at 15 dB and plain NOMP at 0 dB.
* **Cost:** none on the official bank when the fine-tuned net is used with the decoder (FT dual+SC - orig dual+SC +0.0003
  [-0.0001, +0.0008]; vs NOMP -0.0026 [-0.0040, -0.0013], the same as the original CNN's -0.0030) and none on the clean banks. Latency:
  6.1 ms/scene for the network-only path vs 6.5 ms for NOMP and 74 ms for consistent NOMP (1 thread, batch 1).
* **New classical baseline that matters:** quantisation-consistent NOMP (de-quantisation by projection onto the known ADC cells,
  classical, no learning) is the best classical method in most ADC cells (+0.05 to +0.20 over NOMP at 15 dB). It *hurts* at 3-4 bit at 0 dB
  (-0.03 to -0.07). Any paper claim must be made against it, not against NOMP alone.

## Setup

* Banks: stress M5 (`stress_sim.base_scenes(500, L=3, snr, seed)` -> `generate(base, 'M5', b)`, peak AGC), b = 4,3,2,1, SNR 15 / 0 dB,
  seeds 5015 / 5000, the same as `stress/run_stress.py`. **Y identity confirmed** (`diag.log`): NOMP on the regenerated Y reproduces
  `stress/cache/preds__M5_<b>_snr<s>.npz` exactly (max diff 0.0 rad), `stress_sim.adc` equals the independent `adv_common.adc_peak` (max
  diff 0), and Y == adc(clean Y). Fresh replicate: the same generator with **new seeds 8315 / 8300**, 1000 scenes per cell (seeds used
  nowhere else, checked by grep). Clean banks: stress clean, seeds 5015/5000, 500 scenes. Official: frozen `eval_bank.npz`, all 8000 scenes.
* All methods are given the true L = 3. Metric: paper-style Pd (|err| <= 1 deg, mean over SNR groups). Every method returns 3 estimates
  per scene (checked, `supp_*.log` "n-estimates histogram"), so Pd is not inflated by dropped estimates (pd_strict == pd_paper).
* Paired bootstrap: 2000 resamples within SNR groups, seed 0. The "best classical" method of each cell is chosen **on the test bank
  itself** (this favours the classical side).
* Classical methods (13): NOMP (os 4, rc 3); NOMP+SC default (lam 1, tau 5); NOMP+SC tuned (lam 1, tau 2, 4 iters, frozen from
  stress/adversarial, tuned on 9900/9915); (i) FFT-peak seeds (top-3 local maxima of 4x |FFT2(Hant)| as the heatmap of decode 'heat')
  +/- SC; (ii) classical dual (greedy vs FFT-peak seeds by residual) +/- SC; (iii) NOMP os 8 rc 6; (iv) multi-start K6 (top-6 FFT
  maxima, all 20 subsets + greedy, lowest residual); **consistent NOMP** (8 iterations: fit the L-path model, clip it into the known
  quantisation cells of every Re/Im sample, re-run NOMP / cyclic on the de-quantised data, keep the lowest cell inconsistency; fixed a
  priori, ADC banks only); FFT parabolic os4 / os16 (the classical counterpart of the network-only read-out: FFT local maxima +
  parabolic interpolation, no refinement); consistent parabolic (FFT-parabolic seeds -> consistent NOMP).
* Network methods: original CNN (final.pt) heat+SC, dual+SC, network only; fine-tuned CNN (cache/adc_ft.pt) heat+SC, dual+SC, NOMP on
  its Hc (+SC), network only (`parabolic_heat_decode`, notebook lines 650-668), FT heat + consistent (FT heat+SC solution as the start
  of consistent NOMP). Reference: oracle-seeded (true (u,v) -> 3 cyclic rounds; sees the ground truth).

## Step 1: why NOMP fails, and classical fixes (diag.log, diag2.log, eval_m5.log, supp_m5.log)

| (500 scenes, stress seeds) | clean 15 | b4 15 | b2 15 | b1 15 | clean 0 | b2 0 | b1 0 |
|---|---|---|---|---|---|---|---|
| NOMP Pd | 0.929 | 0.773 | 0.263 | 0.179 | 0.690 | 0.356 | 0.169 |
| first greedy detection within 1 deg of strongest path | 0.896 | 0.702 | 0.052 | 0.020 | 0.666 | 0.226 | 0.062 |
| median cell distance of first detection | 0.009 | 0.041 | 0.209 | 0.260 | 0.038 | 0.122 | 0.232 |
| true paths with a 4x-FFT local max within 0.5 cell, in top 3 | 0.915 | 0.915 | 0.857 | 0.755 | 0.873 | 0.754 | 0.529 |
| oracle solution has LOWER LS residual than NOMP's | 0.24 | 0.154 | 0.034 | 0.004 | 0.112 | 0.026 | 0.012 |
| oracle-seeded Pd (3 cyclic rounds) | 0.938 | 0.789 | 0.381 | 0.575 | 0.744 | 0.513 | 0.512 |
| ideal 64-grid seeds, no refinement | 0.658 | 0.658 | 0.658 | 0.658 | 0.662 | 0.662 | 0.662 |
| ideal 64-grid seeds + Newton/cyclic | 0.928 | 0.783 | 0.374 | 0.430 | 0.729 | 0.484 | 0.419 |

Diagnosis: at 1-2 bit the coarse search is *not* lost, because the true paths still sit at FFT local maxima (75-86% in the top 3 at 15 dB). NOMP's estimates are
near misses (59% / 29% of the wrong estimates are within 0.25 cell at b2 / b1, 15 dB). The quantiser distorts the beamspace, so the
LS-optimal (u,v) is shifted: the oracle-started solution converges to a median of 0.13-0.20 beam cells from the truth (1 deg is about
0.14 cell at broadside), and 10 or 30 cyclic rounds give the same Pd as 3. The oracle "gap" (+0.40 / +0.34 at b1) is a *different local
optimum* near the truth, and its residual is higher than NOMP's in 99.6% / 98.8% of scenes. The objective prefers NOMP's wrong
answer, so no better search in this objective can recover the gap. Seeding (i)-(iii) and multi-start (iv) therefore change nothing
(within -0.03..+0.002 of NOMP everywhere). Only methods that change the objective help: consistent NOMP (+0.05..+0.20 at 15 dB,
+0.05 at 0 dB for b <= 2, but -0.03 / -0.07 at b4 / b3, 0 dB), or a direct estimator that bypasses LS.

## Step 2: fine-tuning (train_ft.py, train.log, train_hist.json, fig_train.png)

From `outputs/checkpoints/IABRv2/final.pt` (not modified). Every batch is half the original training distribution
(`iabr2_sim.make_batch`, notebook CFG: L 1..9, SNR -15..24 dB, 20% clean, phase <= 8 deg, gain <= 3 dB) and half the same samples passed
through `stress_sim.adc(Y, b, 'peak')`, b ~ U{1,2,3,4}, before `to_ri`. Loss: the original loss (focal heatmap + 50 x IABC MSE). Adam,
batch 128, 200-step linear warm-up, cosine 3e-4 -> 1e-5, grad-norm clip 5, 4500 steps (576k samples), 6 threads, 66.9 min, run detached.
Data seeds `default_rng([31337, step])`, monitor batch `default_rng([31338, 0])` (256 samples; loss only, not used for selection; the final
weights are used). Output `cache/adc_ft.pt` (state_dict, 830 kB); resumable checkpoint `cache/adc_ft_ckpt.pt`. Earlier attempts 1/2
(shared-CPU load, 11 s and 2 s/step) were aborted without a checkpoint (`train_attempt{1,2}_aborted.log`).
Fixed monitor batch, heat focal loss: ADC half 0.946 -> 0.790 (most of the drop happens in the first 700 steps), original half
0.470 -> 0.472 (unchanged); IABC MSE unchanged (4.15e-3 / 4.98e-3). Training loss (50-step means) 0.99 -> 0.89.

## Step 3: evaluation (eval_*.log, supp_*.log, report.log)

Headline per cell: the best classical method (13 methods, picked per cell on the test bank) vs the fine-tuned network-only read-out and
vs the best fine-tuned network+decoder variant. Paired 95% CI; * = CI excludes 0. m5 = stress seeds (500/cell), fresh = new seeds (1000/cell).

| set | cell | best classical | Pd | FT network only | diff [CI] | orig network only | best FT+decoder | diff [CI] | oracle-seeded |
|---|---|---|---|---|---|---|---|---|---|
| m5 | b4_snr15 | consistent NOMP | 0.843 | 0.546 | -0.297 [-0.318,-0.277]* | 0.562 | FT heat + consistent 0.837 | -0.006 [-0.012,+0.000] | 0.789 |
| m5 | b3_snr15 | consistent NOMP | 0.699 | 0.609 | -0.090 [-0.110,-0.070]* | 0.431 | FT heat + consistent 0.676 | -0.023 [-0.034,-0.012]* | 0.538 |
| m5 | b2_snr15 | consistent NOMP | 0.430 | 0.559 | +0.130 [+0.110,+0.148]* | 0.244 | FT heat + consistent 0.448 | +0.018 [+0.003,+0.034]* | 0.381 |
| m5 | b1_snr15 | consistent NOMP | 0.225 | 0.399 | +0.174 [+0.155,+0.192]* | 0.176 | FT heat + consistent 0.310 | +0.085 [+0.072,+0.098]* | 0.575 |
| m5 | b4_snr0 | NOMP | 0.663 | 0.532 | -0.131 [-0.149,-0.115]* | 0.531 | FT NOMP on Hc 0.661 | -0.002 [-0.005,+0.002] | 0.726 |
| m5 | b3_snr0 | classical dual+SC | 0.589 | 0.500 | -0.089 [-0.108,-0.069]* | 0.538 | FT dual+SC 0.587 | -0.001 [-0.005,+0.002] | 0.672 |
| m5 | b2_snr0 | consistent NOMP | 0.407 | 0.432 | +0.025 [+0.009,+0.041]* | 0.355 | FT heat + consistent 0.366 | -0.041 [-0.054,-0.028]* | 0.513 |
| m5 | b1_snr0 | consistent parabolic | 0.226 | 0.229 | +0.004 [-0.010,+0.018] | 0.155 | FT heat + consistent 0.215 | -0.011 [-0.022,+0.002] | 0.512 |
| fresh | b4_snr15 | consistent NOMP | 0.850 | 0.527 | -0.323 [-0.337,-0.308]* | 0.547 | FT heat + consistent 0.840 | -0.009 [-0.014,-0.005]* | 0.795 |
| fresh | b3_snr15 | consistent NOMP | 0.712 | 0.612 | -0.100 [-0.114,-0.086]* | 0.438 | FT heat + consistent 0.692 | -0.021 [-0.028,-0.013]* | 0.536 |
| fresh | b2_snr15 | consistent NOMP | 0.424 | 0.579 | +0.155 [+0.142,+0.168]* | 0.250 | FT heat + consistent 0.453 | +0.029 [+0.018,+0.039]* | 0.380 |
| fresh | b1_snr15 | consistent NOMP | 0.223 | 0.401 | +0.178 [+0.165,+0.192]* | 0.182 | FT heat + consistent 0.306 | +0.083 [+0.074,+0.094]* | 0.571 |
| fresh | b4_snr0 | NOMP os8 rc6 | 0.675 | 0.551 | -0.124 [-0.136,-0.112]* | 0.552 | FT NOMP on Hc 0.674 | -0.000 [-0.004,+0.003] | 0.737 |
| fresh | b3_snr0 | multi-start K6 | 0.603 | 0.519 | -0.083 [-0.095,-0.071]* | 0.547 | FT dual+SC 0.601 | -0.001 [-0.004,+0.002] | 0.683 |
| fresh | b2_snr0 | consistent NOMP | 0.420 | 0.436 | +0.016 [+0.005,+0.028]* | 0.372 | FT heat + consistent 0.384 | -0.036 [-0.044,-0.026]* | 0.529 |
| fresh | b1_snr0 | consistent NOMP | 0.217 | 0.229 | +0.012 [+0.001,+0.022]* | 0.153 | FT heat + consistent 0.215 | -0.002 [-0.010,+0.007] | 0.504 |

Full Pd tables for every method and cell (m5, fresh, clean, official, official by SNR) are in `report.log`; network minus best classical
with CIs for every method are in the second table of each set there.

Other comparisons (paired 95% CI, stress M5 banks):
* FT vs original CNN through the decoder: FT dual+SC - orig dual+SC is within +/-0.002 in all 8 cells (no CI excludes 0). FT heat+SC -
  orig heat+SC: +0.048 [+0.038, +0.058] (b1 15), +0.013 [+0.000, +0.026] (b2 15), but -0.016 (b3 15) and -0.034 (b2 0). The fine-tuned heatmap
  helps the heat-seeded decoder only in a few cells. Even its best cell (b1 15, 0.225) only *ties* consistent NOMP.
* FT network only - orig network only (`res2_m5.json`): +0.316 / +0.223 at b2 / b1, 15 dB; +0.178 at b3 15; +0.077 / +0.074 at b2 / b1, 0 dB;
  -0.017 (b4 15), +0.001 (b4 0), -0.038 (b3 0); +0.008 [+0.005, +0.010] on the official bank. So fine-tuning is what creates the 1-2 bit gain.
* Oracle-seeded is not an upper bound at 2-4 bit / 15 dB. It is *below* consistent NOMP (b4 -0.054, b3 -0.161, b2 -0.048), because it
  converges to the biased LS optimum.

Official bank (8000 scenes, L=3) and clean banks (regression):

| method | official Pd | clean 15 dB | clean 0 dB |
|---|---|---|---|
| NOMP | 0.7581 | 0.929 | 0.690 |
| best classical (NOMP os8 rc6) | 0.7598 | 0.931 | 0.690 |
| orig dual+SC | 0.7551 | 0.925 | 0.690 |
| FT dual+SC | 0.7555 | 0.924 | 0.689 |
| orig heat+SC | 0.7503 | 0.918 | 0.685 |
| FT heat+SC | 0.7508 | 0.918 | 0.687 |
| orig network only | 0.4506 | 0.448 | 0.535 |
| FT network only | 0.4584 | 0.464 | 0.546 |
| oracle-seeded | 0.8261 | 0.938 | 0.744 |

FT dual+SC - orig dual+SC: official +0.0003 [-0.0001, +0.0008], clean 15 -0.0007 [-0.0020, +0.0007], clean 0 -0.0003 [-0.0037, +0.0027]
-> **no regression**. FT dual+SC - NOMP on official -0.0026 [-0.0040, -0.0013] (the original CNN: -0.0030), and NOMP os8 rc6 beats NOMP by
+0.0017 [+0.0011, +0.0023]: the classical baseline still wins on ideal hardware.

Latency (`latency.log`; 1 thread, batch 1, median of 40 scenes, b1 15 dB bank): NOMP 6.5 ms, NOMP+SC tuned 12.8, classical dual 8.8,
NOMP os8 rc6 10.1, multi-start K6 50.9, consistent NOMP 74.4; CNN forward 5.8, FT network only (CNN + parabolic) 6.1, FT heat+SC 12.5,
FT dual+SC 18.3 ms.

## Step 4: verdict

* **Where the fine-tuned network beats every classical baseline** (CI excludes 0 on both the stress and the fresh seeds), always as the
  network-only read-out:
  b = 2, 15 dB: +0.130 [+0.110, +0.148] (stress), +0.155 [+0.142, +0.168] (fresh), 0.56-0.58 vs 0.42-0.43 for consistent NOMP and 0.26-0.27 for NOMP;
  b = 1, 15 dB: +0.174 [+0.155, +0.192] / +0.178 [+0.165, +0.192], 0.40 vs 0.22 (NOMP 0.18);
  b = 2, 0 dB: +0.025 [+0.009, +0.041] / +0.016 [+0.005, +0.028] (small).
  b = 1, 0 dB: tie on the stress bank (+0.004 [-0.010, +0.018]), borderline on the fresh bank (+0.012 [+0.001, +0.022]). This is **not claimed**.
  The hybrid FT heat + consistent also beats the best classical method at b2/b1 15 dB (+0.018..+0.085, replicated), but it is below network-only there.
* **Where it does not:** b = 3, 4 (both SNRs) and no ADC. There the network-only read-out loses by 0.08-0.32, and every network+decoder variant
  is at most equal to the best classical method (within 0.002 at 0 dB, -0.006..-0.023 vs consistent NOMP at 15 dB).
* **Mechanism:** this is *not* "better starting points for the decoder". With a coarse ADC, the decoder's LS objective prefers wrong
  answers. Any seed, including the truth, is refined towards them. The network wins by **not** being refined: it learns a direct
  quantisation-aware map from the 1-2 bit beamspace to angles. Its ceiling is the 32x32 heatmap read-out. Network-only Pd falls with SNR on the
  official bank (0.55 at 0-5 dB, 0.44 at 25 dB), and this read-out limit is also why it loses at 3-4 bit.
* **Cost:** no Pd cost on the official / clean banks when the fine-tuned weights are used with the decoder (FT dual+SC == orig dual+SC),
  so one set of weights can serve both regimes with a bit-aware switch (network-only if b <= 2, else decoder/classical). Latency of the
  network-only path is 6.1 ms/scene, the same as NOMP and 12x faster than consistent NOMP.
* **Caveats:** the ADC model is the stress simulator's (peak AGC, no clipping, uniform mid-rise quantiser), and the network was trained on
  it. There is no out-of-model ADC test (dither, clipping AGC, different b mix). L is given to every method. Consistent NOMP is a classical method
  designed here a priori, without tuning. A stronger quantisation-aware classical estimator (e.g. 1-bit ML / GAMP with a probit likelihood) was not
  implemented, and it is the obvious next baseline to try before any paper claim. The best classical method is picked per cell on the test bank, which
  favours the classical side.

## Files

Scripts: `acommon.py` (helpers, classical methods incl. consistent NOMP / multi-start), `diag.py`, `diag2.py` (step 1 diagnosis),
`train_ft.py` (step 2), `evaluate.py` (step 3; decoders on chunks of 400 scenes), `supp.py` (no-refinement classical counterparts,
orig network only, consistent parabolic; added after the first M5 results), `latency.py`, `run_all.py`, `run_supp.py` (detached sequential
drivers), `make_report.py` (tables, results.json, figures), `write_report.py` (this file's assembly). Results: `res_<set>.json` (evaluate),
`res2_<set>.json` (evaluate + supp, used for the tables), `diag.json`, `diag2.json`, `latency.json`, `train_hist.json`, `results.json`.
Weights: `cache/adc_ft.pt` (fine-tuned state_dict, used by the next stage), `cache/adc_ft_ckpt.pt` (resume checkpoint).
Large caches (regenerable from the fixed seeds):
`C:/Users/Milon/AppData/Local/Temp/claude/D--thesis/a5db9a29-d75e-4561-834b-cd0638a16d91/scratchpad/dr_cache/finetune_adc/`
(`preds_<set>__<bank>.npz`, `stats_<set>__<bank>.npz`, `stats2_<set>__<bank>.npz`). The small `cache/*_smoke.npz` files and
`res_m5_smoke*.json` are code tests (40 scenes) and are not results.
Seeds: stress 5000/5015 (reused for the Y identity check), fresh 8300/8315 (new), training [31337, step], monitor [31338, 0], bootstrap 0.


---

## SOURCE FILE: finetune/adversarial/VERDICT.md
(original path: paper/evidence/deep_research/finetune/adversarial/VERDICT.md)

# Adversarial check of the fine-tuning claims: verdict

Folder: `D:/ai_ml_project/paper/evidence/deep_research/finetune/adversarial/`. Every number below comes from a script in this folder; its stdout is in the `.log` file of the same name. Paired bootstrap: 2000 resamples within SNR groups, seed 0. `*` means the 95% CI excludes 0. Pd = `pd_paper`. Every method gets the true L = 3 and the same Y.

## Bottom line

- **The headline ADC win is REFUTED.** At 1–2 ADC bits, a classical maximum-likelihood estimator under the exact quantiser likelihood (no learning, its one constant set a priori and confirmed on separate seeds) beats the fine-tuned CNN read out directly in all four cells:
  - +0.121\* (b1, 15 dB)
  - +0.089\* (b2, 15 dB)
  - +0.036\* (b1, 0 dB)
  - +0.038\* (b2, 0 dB)
  - The network's lead over the ADC stage's own classical set (consistent NOMP) does reproduce exactly. That set was simply not the best classical method.
- **The imperfection "learned seeds" wins are REFUTED for phase noise (M6).** A phase-noise-aware Gaussian ML (PN-ML, no learning, known phase-noise level) beats the learned-seed path at M6 30° / 15 dB (−0.026\*) and M6 30° / 0 dB (−0.011\*). It ties at M6 20° / 15 dB (−0.007, n.s.).
- **The M2 position-error win SURVIVES.** It held against every classical method I built (+0.044\* vs NOMP on new seeds). My position-error MAP estimator did not help: it scored −0.012\* vs NOMP.
- **What the network is really worth here is starting points for a physics-model ML estimator, not a replacement for one.** Using the network output as an extra starting point of the classical ML gives the best Pd of all in every cell tested:
  - ADC b1 / 15 dB: +0.032\* over ML from classical starts; +0.018\* over a wider classical restart search
  - M6 30° / 15 dB: +0.045\* (hybrid with all starts); 20° / 15 dB: +0.029\*; 30° / 0 dB: +0.012\*
  - M2 0.2: POS-MAP started from the learned seeds gains +0.038\* over POS-MAP from classical starts, but stays below the plain learned-seed path
  - The ADC hybrid gain replicates on a new bank (s9, seed 9515): +0.036* at b1 and +0.011* at b2, both at 15 dB.
- **The no-regression claims are CONFIRMED in the narrow sense stated.**
  - ADC-FT dual+SC vs the original IABR-v2 dual: +0.0003 on the official bank.
  - Adapted vs original learned decoder: +0.0001.
  - Every learned decoder path still sits below plain NOMP on ideal hardware, by −0.003\* to −0.009\*.

## 1. Audit of the scripts (step 1)

`s1_audit.py` / `s1_audit.log`, `t0_unit.py` / `t0_unit.log`, `t1_unit_s8.py` / `t1_unit_s8.log`, plus reading the code.

- **Training seeds are disjoint from test and tuning seeds.**
  - ADC fine-tuning uses `default_rng([31337, step])` (`finetune/adc/train_ft.py`); the monitoring batch uses `[31338, 0]`.
  - The imperfection stage uses `[71000000(+1, +2), step]` (`finetune/imp/train_imp.py`, `icom.py`).
  - The learned-decoder adaptation uses `[61000000, step]` (`nn_decoder_adapt/ld_adapt_adc.py`).
  - These are 2-word SeedSequence entropies; all test and tuning banks use scalar seeds (5000/5015, 8300/8315, 8400/8415, 87xx, 9415/9425/9515). A grep over 1341 text files shows each training seed only in its own stage's files. First-draw check: the streams differ (`s1_audit.log`).
- **No test bank is used to pick checkpoints or thresholds.** All three training scripts save the final weights. The monitoring loss is logged only (`train_ft.py` lines 10–11, 104; `train_imp.py` lines 12, 97; `ld_adapt_adc.py` line 141).
  - The "best classical" method in the earlier stages is picked on the test bank. This favours the classical side, so it does not inflate the network wins.
- **Checkpoints are the right ones** (md5 in `s1_audit.log`).
  - `final.pt` and `lurd.pt` are unchanged.
  - `adc_ft.pt` differs from `final.pt` by 14% relative L2; `imp_ft.pt` by 7.7%.
  - `ld_adc_final_run.pt` is the adapted decoder (4,803 params).
- **The generators match `stress_sim.generate`.**
  - `train_ft.batch` applies the same `SS.adc(Y, b, 'peak')`.
  - `adc(generate('clean'))` equals `generate('M5', b)` exactly for b = 1..4 (`t0_unit.log` (2)).
  - The ML model's mean at the true parameters equals noiseless Y to 1.8e-14 (`t0_unit.log` (1)).
  - The M2 model in s8 equals noiseless `generate('M2', 0.2)` to 9e-15 (`t1_unit_s8.log` (1)).
  - The noise std `sqrt(10^(-SNR/10)/2)` per real component in `stress_sim.base_scenes` is the σ that the ML estimators assume.
- **ADC cells can be recovered from Y and b alone** (peak AGC, no clipping). 100% of unquantised samples fall inside the recovered cell for b = 1..4 (`t0_unit.log` (2)).
- **Analytic gradients and curvatures match finite differences** for the quantiser NLL, the M2 Jacobian and the PN-ML gradient: relative error ≤ 1.4e-9 (`t0_unit.log` (3), `t1_unit_s8.log`).
- **The classical baselines are fair.**
  - Tuned self-calibration = `selfcal(H, U, V, 1.0, 2.0, rc=2, iters=4)` (`acommon.SC_TUNED`, line 32), the setting from `stress/adversarial/replicate.py`.
  - The FFT-peak and dual paths match `finetune/imp/evaluate.py`: top-3 4× FFT maxima → Newton → cyclic rc3; dual = lower antenna-domain residual.
- **Same Y for all methods.** Within each script every method reads the same `Y` array. My NOMP numbers on the official bank reproduce the frozen ones exactly (0.7581, `s5_official.log`).
- **No code bug found that changes a published number.**
  - Known reporting defect: `finetune/adc/write_report.py` reads a temp file that has since been deleted, so it cannot be rerun. The ADC stage already disclosed this.
  - The M3 claim in `finetune/imp/REPORT.md` credits the FT trunk + v2b, but the gain belongs to v2b (section 4).

## 2. ADC: the quantiser-ML baseline (step 4, priority)

**Estimator** (`mlq.py`, `advc.ml_quant`): exact interval-censored Gaussian log-likelihood. For each Re/Im sample, the term is log(Φ((hi−μ)/s) − Φ((lo−μ)/s)). Cells come from the receiver's own ADC (b bits, peak AGC); the noise σ is known.
- Levenberg–Marquardt over (u, v, complex gains) with exact curvature.
- 13 classical starts: consistent NOMP, NOMP, consistent parabolic, and all 3-subsets of the top-5 FFT local maxima. A censored-data EM start is added. Per scene, the lowest NLL wins; no ground truth is used.
- The only constant, κ (noise-std inflation), was tuned on separate banks (seeds 8730/8745, 300 scenes, `s2_tune.log`). It came out at κ = 1.0, the a-priori value, so the estimator is effectively untuned.

**Test:** fresh banks, seeds 8715 (15 dB) / 8700 (0 dB), 1000 scenes per cell (`s3_adc_test.log`).

| cell | FT network only | consistent NOMP (ADC-stage best) | ML (all starts) | ML − network only | network only − consistent NOMP (replication of the claim) |
|---|---|---|---|---|---|
| b1, 15 dB | 0.419 | 0.237 | **0.540** | **+0.121 [+0.106, +0.137]\*** | +0.182\* |
| b2, 15 dB | 0.593 | 0.451 | **0.682** | **+0.089 [+0.076, +0.103]\*** | +0.141\* |
| b1, 0 dB | 0.239 | 0.226 | **0.275** | **+0.036 [+0.025, +0.046]\*** | +0.013\* |
| b2, 0 dB | 0.438 | 0.422 | **0.476** | **+0.038 [+0.026, +0.049]\*** | +0.016\* |

- **One start is enough.** ML from the consistent-NOMP start alone still beats the network: +0.109\*, +0.083\*, +0.027\*, +0.032\*.
- **Robust to a wrong noise level at 15 dB.** With the assumed SNR off by ±5 dB (single start), ML still wins:
  - b1, 15 dB: +0.070\* / +0.072\*
  - b2, 15 dB: +0.023\* / +0.013\*
  - At 0 dB a wrong noise level makes it tie or lose: b1 +0.012\* / −0.003; b2 +0.006 / −0.022\*.
- **The learned decoder path loses to ML.** FT-CNN + adapted learned decoder − ML (all starts): −0.267\*, −0.322\*, −0.067\*, −0.082\*. The nn_decoder_adapt claim (b1 / 15 dB beats the best classical method) is refuted. Against consistent NOMP it still replicates (+0.036\*).
- **Latency** (1 thread, batch 1, `s6_latency.log`):

| method | ms per scene |
|---|---|
| FT network only | 6.2 |
| NOMP | 5.8 |
| consistent NOMP | 76.9 |
| ML from consistent NOMP (1 start) | 93.8 |
| ML (all starts) | 482 |

  The network keeps a 15–80× speed advantage at a cost of 0.04–0.12 Pd. That is a latency trade-off, not an accuracy win.
- **Distance to the ML objective's own limit.** Starting ML from the true angles gives 0.626 / 0.719 / 0.439 / 0.540, so ML (all starts) is 0.04–0.16 below that limit.

**Hybrid** (network output as one more ML start; reported separately, not part of the classical set):
- ML from FT network seeds − ML (all starts): +0.032\* (b1 / 15 dB); +0.005, −0.001 and −0.004 in the other cells (all n.s.).
- **Can a wider classical search close it?** (`s7_restarts.py`, same bank, b1 / 15 dB) The wider search uses K = 7 FFT maxima (35 subsets), the other starts, EM, and 8 jittered restarts (±½ cell) around the winner.
  - Wide search − ML (all starts): +0.014 [+0.009, +0.020]\*
  - ML from FT seeds − wide search: +0.018 [+0.010, +0.027]\*
  - Wide search − network only: +0.135\*
  - So more classical restarts close about 40% of the hybrid gap but not all of it.

**Replication on a new bank** (`s9_hybrid_rep.py`, seed 9515, 15 dB, 1000 scenes, same code, nothing tuned):

| cell | FT network only | consistent NOMP | ML (all starts) | ML − network only | ML from FT seeds − ML | ML all starts + FT seeds − ML |
|---|---|---|---|---|---|---|
| b1, 15 dB | 0.412 | 0.232 | 0.525 | **+0.113 [+0.097, +0.128]\*** | +0.028 [+0.018, +0.038]\* | **+0.036 [+0.028, +0.044]\*** |
| b2, 15 dB | 0.574 | 0.439 | 0.665 | **+0.092 [+0.078, +0.106]\*** | +0.004 [−0.003, +0.010] | **+0.011 [+0.007, +0.016]\*** |

- **The refutation replicates:** quantiser ML beats network only by +0.11 / +0.09.
- **The network lead over consistent NOMP replicates too:** +0.180\* / +0.135\*.
- **The hybrid gain replicates at b1 / 15 dB.** Adding the network output as one more ML start lifts Pd by +0.028\* to +0.036\*, and by +0.011\* at b2 / 15 dB.

## 3. Phase noise (M6) and position error (M2): physics-model classical estimators (step 3)

**Simple fixes** (`s4_imp.log`, new seeds 8775 / 8760, 1000 scenes): self-cal with 8 iterations, NOMP os16 rc6 + self-cal, multi-start K6, the FFT-peak classical analogue. None of these closes any gap; all are equal to or below NOMP os8 rc6. The imp-stage wins replicate against that set:

| cell | learned seeds − best simple classical |
|---|---|
| M6 30°, 15 dB | +0.043\* |
| M6 20°, 15 dB | +0.020\* |
| M2 0.2, 15 dB | +0.034\* |
| M6 30°, 0 dB | +0.017\* |

**Physics estimators** (`s8_physics_ml.py`, new seeds 9415 (15 dB) / 9425 (0 dB), 1000 scenes; no learning; constants = known impairment level, 30 LM iterations, step clip 0.1; starts NOMP, NOMP os8 rc6, FFT-peak seeds, multi-start K6; lowest objective kept).

- **PN-ML.** A Gaussian likelihood using the exact second moments of Y = μe^{jΦ} + n. Per sample, the residual is split into the component along the model value (variance σ² + c_r|m|²) and across it (variance σ² + c_t|m|²). The weights are recomputed at every iteration, and each step is accepted only if it lowers the exact objective.
- **POS-MAP.** Joint LM over the angles, gains and per-element position errors, with a Gaussian prior at the known σ_pos.
  - Main version: the constant and ramp components of the position errors are removed, because the gains and angles absorb them.
  - The full-d version was the a-priori design. It scored below NOMP on the smoke seed 9435, which is what motivated the restriction (`s8_smoke_attempt1.log`, `s8_smoke_attempt2.log`). Both versions are reported.

| cell | NOMP os8 rc6 | learned seeds (FT seeds on Ht+SC) | physics ML (all starts) | learned − physics ML | physics ML (level ×0.5) | physics ML + learned seeds | hybrid − physics ML |
|---|---|---|---|---|---|---|---|
| M6 30°, 15 dB | 0.768 | 0.810 | **PN 0.835** | **−0.026 [−0.037, −0.013]\*** | 0.830 | **0.880** | +0.045\* |
| M6 20°, 15 dB | 0.870 | 0.887 | **PN 0.894** | −0.007 [−0.017, +0.003] | 0.891 | **0.923** | +0.029\* |
| M6 30°, 0 dB | 0.591 | 0.607 | **PN 0.618** | **−0.011 [−0.021, −0.002]\*** | 0.621 | **0.630** | +0.012\* |
| M2 0.2, 15 dB | 0.615 | **0.660** | POS 0.604 (full d 0.603) | +0.056 (point estimate; vs POS ×0.5: **+0.055 [+0.045, +0.066]\***) | 0.604 | 0.633 | +0.029\* |

- **M6:** physics ML beats the learned seeds. The learned path's advantage at 30° (+0.042\* over NOMP os8 rc6) becomes −0.026\*. The result holds with the phase-noise level mis-specified by ×0.5. PN-ML costs 45–61 ms/scene (4 starts, 6 threads, batch 200).
- **M2:** POS-MAP is below NOMP (−0.012\*), so the learned-seed win survives. The position-error MAP is the weakest point of my classical side. A better position-calibration method, for example with more snapshots or a global search, might still close the gap; this is not shown.
- **Hybrid:** starting the physics ML from the learned seeds gives the best Pd in every M6 cell.

## 4. M3 (large phase/gain)

The imp stage reported "FT trunk + v2b" at +0.066\* over EB-ML-g5 (45°, 0 dB). On new seeds (`s4_imp.log`, `s4b_m3pair.log`):
- FT v2b heat+SC: +0.062\* vs EB-ML-g5.
- FT v2b heat+SC − v2b+NOMP+SC tuned: **+0.001 [−0.002, +0.004]**.
- The fine-tuned trunk's own paths are far below v2b+NOMP+SC: FT dual+SC −0.051\*, FT heat+SC −0.046\*.
- The win belongs to the IABC-v2b corrector. Fine-tuning adds nothing (the imp stage's own text agrees).

## 5. Ideal hardware / regression (`s5_official.log`)

| comparison | official 8000 (reproduction) | fresh official-like 2000 (seeds 8780–8787) |
|---|---|---|
| ADC-FT dual+SC − orig dual+SC | +0.0003 [−0.0001, +0.0008] | +0.0006 [−0.0004, +0.0018] |
| ADC-FT dual+SC − NOMP | −0.0026\* | −0.0034\* |
| ADC-FT network only − NOMP | −0.300\* | −0.296\* |
| imp-FT dual+SC (own IABC) − NOMP | −0.0080\* | −0.0082\* |
| imp-FT learned seeds − NOMP | −0.0068\* | −0.0040\* |
| imp-FT no-correction dual+SC − NOMP | −0.0001 | +0.0013 |
| imp-FT v2b dual+SC − NOMP | −0.0010 | −0.0001 |
| ADC-FT + adapted LD − ADC-FT + original LD | +0.0001 [−0.0009, +0.0010] | +0.0004 |
| ADC-FT + adapted LD − NOMP | −0.0071\* | −0.0064\* |
| NOMP os8 rc6 − NOMP | +0.0017\* | +0.0015\* |

## 6. Verdict per claim

| # | claim (stage) | verdict | evidence (new seeds unless noted) |
|---|---|---|---|
| A1 | FT network only beats every classical method at b2 / 15 dB, b1 / 15 dB, b2 / 0 dB (ADC) | **REFUTED** | quantiser ML better by +0.089\*, +0.121\*, +0.038\*; holds with ±5 dB noise mismatch at 15 dB. The lead over the ADC-stage classical set reproduces (+0.14 to +0.18\*) |
| A2 | b1 / 0 dB not claimed (ADC) | consistent | ML +0.036\* over the network |
| A3 | Through the decoder, fine-tuning changes nothing; no regression on official / clean (ADC) | **CONFIRMED** | +0.0003 [−0.0001, +0.0008] official; +0.0006 fresh. Both are −0.003\* vs NOMP |
| A4 | Bit-aware switch (network only for b ≤ 2) is the usable system (ADC) | **REFUTED as an accuracy claim** | quantiser ML is better at b ≤ 2. The switch survives only as a low-latency option (6 ms vs 94–482 ms) |
| D1 | Adapted learned decoder beats the best classical method at b1 / 15 dB (nn_decoder_adapt) | **REFUTED** | −0.267\* vs quantiser ML (still +0.036\* vs consistent NOMP) |
| D2 | Adapted decoder: no regression vs the original learned decoder (nn_decoder_adapt) | **CONFIRMED** | +0.0001 [−0.0009, +0.0010] official; costs −0.007\* vs NOMP, as reported |
| I1 | Learned seeds win at M6 30° / 15 dB, +0.046\* (imp) | **REFUTED** | reproduces vs simple classical (+0.042\*) but PN-ML is better: −0.026\* |
| I2 | Learned seeds win at M6 20° / 15 dB, +0.016\* (imp) | **REFUTED** (no longer a win) | +0.017\* vs simple classical; −0.007 (n.s.) vs PN-ML |
| I3 | Learned seeds win at M6 30° / 0 dB, +0.016\* (imp) | **REFUTED** | −0.011\* vs PN-ML |
| I4 | Learned seeds / FT heat win at M2 σ 0.2 / 15 dB, +0.035\* (imp) | **CONFIRMED (against the classical methods built here)** | +0.044\* vs NOMP, +0.055\* vs POS-MAP. A stronger position-calibration baseline is still missing |
| I5 | M3 wins (FT trunk + v2b) (imp) | **REFUTED as a fine-tuning win** | FT v2b − v2b+NOMP+SC = +0.001 (n.s.); the gain is IABC-v2b's |
| I6 | Fine-tuned pipelines cost 0.006–0.012 Pd on ideal hardware (imp) | **CONFIRMED** | own-IABC dual −0.008\*; learned seeds −0.0068\* official / −0.0040\* fresh |
| H1 | (new) Network output as a seed for a physics-model ML gives the best Pd | **CONFIRMED for ADC at 15 dB (b1 strongly, b2 small); M6 single bank only** | ADC b1 / 15 dB +0.032\* (8715), +0.036\* (9515); b2 +0.011\* (9515); +0.018\* vs wide search; M6 +0.012\* to +0.045\* |

**H1 is CONFIRMED** (replicated on seed 9515). The network output is a useful extra starting point for the quantiser ML: +0.036\* at b1 / 15 dB and +0.011\* at b2 / 15 dB, over ML from classical starts. A wider classical restart search closes only part of the gap at b1 / 15 dB (+0.018\* remains, seed 8715). Not shown at 0 dB, where ML from FT seeds − ML is −0.001 and −0.004 (n.s.). For M6 it holds on one new bank each (+0.012\* to +0.045\*) and has not been replicated on a second bank.

## Caveats

- Every method gets the true L = 3.
- The ML estimators get the noise variance; PN-ML and POS-MAP also get the impairment level. A mis-specified level (×0.5) is tested for M6 / M2, and the noise level ±5 dB for ADC. The network was trained over a range of levels.
- Only the training ADC model was tested (peak AGC, uniform quantiser).
- **GAMP / Bussgang:** neither was implemented. The exact-likelihood LM with EM and many starts is a stronger estimator for this problem size (it is the target that GAMP approximates).
- ML (all starts) is 15–80× slower than the network.
- PN-ML latency was measured at batch 200 with 6 threads, not 1 thread at batch 1.
- POS-MAP's design was changed once after the smoke seed (no test seed was involved). Both versions are reported, and both lose to NOMP.

## Seeds used in this stage

All were checked with grep as unused in any `.py` / `.ipynb` under `D:/ai_ml_project` before use; some appear as numbers inside `.md` / `.json` tables.

| purpose | seeds |
|---|---|
| ADC test | 8700 (0 dB), 8715 (15 dB) |
| ADC κ tuning | 8730, 8745 |
| imperfection replicate | 8760, 8775 |
| official-like | 8780–8787 |
| physics-ML test | 9415 (15 dB), 9425 (0 dB) |
| physics-ML smoke | 9435 |
| hybrid replicate | 9515 |
| s7 jitter | `default_rng([8715, 7])` |
| bootstrap | 0 |

## Files

- **Scripts and logs:** `advc.py`, `mlq.py`, `t0_unit.*`, `t1_unit_s8.*`, `s1_audit.*`, `s2_tune.*` (+ `tune.json`, `tune_parts/`), `s3_adc_test.*`, `s4_imp.*`, `s4b_m3pair.*`, `s5_official.*`, `s6_latency.*`, `s7_restarts.*`, `s8_physics_ml.*` (+ `s8_smoke*.log`), `s9_hybrid_rep.*`, `run_all.*`.
- **Per-scene caches** (regenerable from the seeds): `C:/Users/Milon/AppData/Local/Temp/claude/D--thesis/a5db9a29-d75e-4561-834b-cd0638a16d91/scratchpad/dr_cache/finetune_adv/`.
