# Source links: add these as WEB sources in NotebookLM (the PDFs are not copied here)

Use NotebookLM -> Add source -> Website, and paste each URL. These arXiv links were verified in the project's study notes. Papers that are not on arXiv (marked "manual") must be downloaded from IEEE Xplore via BUET access and added as PDF.

## Low-resolution ADC papers (the core of the ADC story)
- Mo and Heath, "Capacity analysis of one-bit quantized MIMO systems with transmitter CSI", IEEE TSP 63(20), 2015: https://arxiv.org/abs/1410.7353
- Li, Tao, Seco-Granados, Mezghani, Swindlehurst, Liu, "Channel estimation and performance analysis of one-bit massive MIMO systems", IEEE TSP 65(15), 2017: https://arxiv.org/abs/1609.07427
- Mo, Schniter, Heath, "Channel estimation in broadband mmWave MIMO systems with few-bit ADCs", IEEE TSP 66(5), 2018: https://arxiv.org/abs/1610.02735
- Zhu, Zhang, Zhang, Fang, Qu, GNOMP (few-bit line spectra), IEEE TAES 62, 2026: https://arxiv.org/abs/2307.00491
- Dreifuerst and Heath, SignalNet, IEEE TSP 70, 2022: https://arxiv.org/abs/2106.05490
- Hu, Sun, Zhang, one-bit single-snapshot DOA with model-based learning, IEEE JSTSP 2025: https://arxiv.org/abs/2502.17473
- Khobahi, Shlezinger, Soltanalian, Eldar, LoRD-Net, IEEE TSP 69, 2021: https://arxiv.org/abs/2102.02993
- Zhu, Zhang, Meng, VALSE-EP (gridless, quantized samples): https://arxiv.org/abs/1811.05680
- Stein, Bar, Nossek, Tabrikian, channel estimation with 1-bit ADC and unknown threshold, IEEE TSP 2018 (abstract-level only in the project): https://arxiv.org/abs/1703.02008
- Atzeni, Tolli, Durisi, low-resolution massive MIMO under hardware power constraints (abstract-level only): https://arxiv.org/abs/2112.02021
- Walden, "Analog-to-digital converter survey and analysis", IEEE JSAC 17(4):539-550, 1999: manual (IEEE Xplore)
- Liu et al., "Low-resolution ADCs for wireless communication: a comprehensive survey", IEEE Access 2019 (abstract-level only): https://ieeexplore.ieee.org/document/8758925

## Classical estimators
- Mamandipoor, Ramasamy, Madhow, NOMP, IEEE TSP 64(19), 2016: https://arxiv.org/abs/1509.01942
- NOMP-CFAR (Xu et al., IEEE TAES 2023): https://arxiv.org/abs/2210.10302
- Rangan, GAMP, ISIT 2011: https://arxiv.org/abs/1010.5141
- Monga, Li, Eldar, "Algorithm unrolling", IEEE SPM 38(2), 2021: https://arxiv.org/abs/1912.10557

## Hardware error ranges used to justify the impairment model
- Axiro Semiconductor, F5288 short-form datasheet Rev. 2.00 (typical 1 / 1.4 deg RMS phase error, 0.14 / 0.09 dB gain step error): manual (https://www.axiro.com/en/products/phased-array-beamformers -> View Datasheet)
- Bhatta, Park, Baek, Kim, Sensors 23(13):6124, 2023: https://doi.org/10.3390/s23136124
- Seo, Lee, Lee, Shin, Sensors 24(4):1087, 2024: https://doi.org/10.3390/s24041087

## Base papers (PDFs are in the PDF_papers folder)
- Lloria et al., IEEE TVT 75(6):10200-10210, 2026, doi 10.1109/TVT.2025.3637908 (U-Net, ResNet benchmark)
- Meneses-Albala et al., J. Supercomputing 82(3), art. 112, 2026, doi 10.1007/s11227-026-08246-6 (fine-tuned U-Net under phase errors)
