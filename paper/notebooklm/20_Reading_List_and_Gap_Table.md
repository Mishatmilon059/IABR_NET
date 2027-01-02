# Reading list (from IABR_Papers_To_Read.xlsx)

Notes here are study notes, not quotations. Check the original paper before citing.

## 1. Model-based Online Millimeter-wave Channel Sensing with Learned Empirical Priors
- Authors, venue: P. Khirwadkar, B. D. Rao, P. Pal; ICASSP 2025
- Link: https://par.nsf.gov/servlets/purl/10599162 (link in 19_Reading_List_Links.txt)
- Priority 1, A. সবচেয়ে কাছের কাজ (gap)
- কী করেছে: RNN দিয়ে ধাপে ধাপে receive beam বাছে; multipath (K=4), প্রতি path-এর AoA; ৩২ antenna, ১৫ pilot
- আমাদের সাথে সম্পর্ক: শুধু receiver দিক, AoD নেই, কোণ grid-এ (৬৪)। সবচেয়ে বিপজ্জনক: reviewer বলবে "এটারই দুই-প্রান্তের সংস্করণ"
- কোন অংশ পড়বেন: পুরোটা; বিশেষ করে policy আর AoA error
- কতটা যাচাই হয়েছে: পুরো পড়া

## 2. Transformer Based Active Sensing for Generalizable Two-Sided Beam Alignment
- Authors, venue: Z. Zhang, W. Yu, J. Zhu, J. Evans; IEEE SPAWC 2025
- Link: https://www.comm.utoronto.ca/~weiyu/2025_SPAWC_David.pdf (link in 19_Reading_List_Links.txt)
- Priority 1, A. সবচেয়ে কাছের কাজ (gap)
- কী করেছে: দুই প্রান্তেই transformer beam বাছে; multipath ৩–১৫ path; 64x32
- আমাদের সাথে সম্পর্ক: শুধু beamforming gain; কোনো AoA/AoD দেয় না
- কোন অংশ পড়বেন: Architecture, ping-pong pilot, baseline
- কতটা যাচাই হয়েছে: পুরো পড়া

## 3. Active Sensing for Two-Sided Beam Alignment and Reflection Design Using Ping-Pong Pilots
- Authors, venue: T. Jiang, F. Sohrabi, W. Yu; IEEE JSAIT 2023
- Link: https://arxiv.org/abs/2305.07130 (link in 19_Reading_List_Links.txt)
- Priority 1, A. সবচেয়ে কাছের কাজ (gap)
- কী করেছে: দুই প্রান্তে LSTM, multipath (৩ path), 64x32
- আমাদের সাথে সম্পর্ক: Beam দেয়, কোণ দেয় না; baseline OMP, NOMP নেই
- কোন অংশ পড়বেন: System model, Sec. IV ফলাফল
- কতটা যাচাই হয়েছে: আংশিক (HTML + সারাংশ)

## 4. Millimeter Wave MIMO Channel Estimation Based on Adaptive Compressed Sensing
- Authors, venue: S. Sun, T. S. Rappaport; ICC Workshops 2017
- Link: https://arxiv.org/abs/1703.08227 (link in 19_Reading_List_Links.txt)
- Priority 1, A. সবচেয়ে কাছের কাজ (gap)
- কী করেছে: Adaptive, দুই প্রান্ত, ২–৬ path, প্রতি path-এর AoA/AoD
- আমাদের সাথে সম্পর্ক: Learning নেই; Newton refinement নেই। আমাদের বাধ্যতামূলক baseline
- কোন অংশ পড়বেন: Algorithm 1–3
- কতটা যাচাই হয়েছে: আংশিক (HTML + সারাংশ)

## 5. Active MIMO Sensing: Optimality Conditions and Exploration-Exploitation Tradeoff
- Authors, venue: N. Ghaddar, K. M. Attiah, W. Yu; arXiv 2026
- Link: https://arxiv.org/abs/2604.17582 (link in 19_Reading_List_Links.txt)
- Priority 1, A. সবচেয়ে কাছের কাজ (gap)
- কী করেছে: Tx ও Rx দুই beam-ই adaptive, একাধিক target
- আমাদের সাথে সম্পর্ক: Learning নেই; monostatic, তাই আলাদা AoA/AoD নেই
- কোন অংশ পড়বেন: ভূমিকা ও tradeoff অংশ
- কতটা যাচাই হয়েছে: সারাংশ পড়া

## 6. Deep Active Learning for mmWave Array-Based Multi-Source AoA Tracking
- Authors, venue: X. Cheng et al.; IEEE TWC 23(9), 2024
- Link: https://doi.org/10.1109/TWC.2024.3391850 (manual download (BUET access))
- Priority 1, A. সবচেয়ে কাছের কাজ (gap)
- কী করেছে: DNN beam বাছে, MUSIC কোণ বের করে (একাধিক source)
- আমাদের সাথে সম্পর্ক: শুধু AoA, tracking। "NN beam + classical decoder" ধারণাটা এখানে আছে, তাই ওটা একা novelty নয়
- কোন অংশ পড়বেন: BUET access দিয়ে পুরোটা
- কতটা যাচাই হয়েছে: শুধু abstract

## 7. Active Sensing for Communications by Learning
- Authors, venue: F. Sohrabi, T. Jiang, W. Cui, W. Yu; IEEE JSAC 2022
- Link: https://arxiv.org/abs/2112.04075 (link in 19_Reading_List_Links.txt)
- Priority 1, A. সবচেয়ে কাছের কাজ (gap)
- কী করেছে: LSTM দিয়ে active sensing; ৬৪ antenna; ২–৩ path-ও দেখানো
- আমাদের সাথে সম্পর্ক: এক প্রান্ত, AoA; baseline OMP, NOMP নেই
- কোন অংশ পড়বেন: Sec. IV (AoA ফলাফল)
- কতটা যাচাই হয়েছে: আংশিক (HTML + সারাংশ)

## 8. Channel Estimation and Hybrid Precoding for Millimeter Wave Cellular Systems
- Authors, venue: A. Alkhateeb, O. El Ayach, G. Leus, R. W. Heath; IEEE JSTSP 2014
- Link: https://arxiv.org/abs/1401.7426 (link in 19_Reading_List_Links.txt)
- Priority 2, B. Adaptive beam: পটভূমি
- কী করেছে: Hierarchical beam দিয়ে adaptive search, multipath
- আমাদের সাথে সম্পর্ক: Learning নেই, কোণ grid-এ। বাধ্যতামূলক baseline
- কোন অংশ পড়বেন: Hierarchical codebook ও multipath algorithm
- কতটা যাচাই হয়েছে: আংশিক

## 9. MMV-Based Sequential AoA and AoD Estimation for Millimeter Wave MIMO Channels
- Authors, venue: W. Zhang, M. Dong, T. Kim; IEEE TCOM 70(6), 2022
- Link: https://arxiv.org/abs/2204.07738 (link in 19_Reading_List_Links.txt)
- Priority 2, B. Adaptive beam: পটভূমি
- কী করেছে: দুই ধাপে AoA তারপর AoD; gridless সংস্করণ আছে; ৪ path
- আমাদের সাথে সম্পর্ক: Learning নেই; শুধু receive beam adaptive
- কোন অংশ পড়বেন: দুই ধাপের algorithm
- কতটা যাচাই হয়েছে: সারাংশ পড়া

## 10. Direction Aided Multipath Channel Estimation for mmWave Systems
- Authors, venue: R. Koirala et al.; VTC2021-Spring
- Link: https://doi.org/10.1109/VTC2021-Spring51267.2021.9448770 (manual download (BUET access))
- Priority 2, B. Adaptive beam: পটভূমি
- কী করেছে: Path-এর কোণ দেখে দুই প্রান্তের beam ধাপে ধাপে ঠিক করে + OMP
- আমাদের সাথে সম্পর্ক: Learning নেই, gridless নয়
- কোন অংশ পড়বেন: Beam refinement নিয়ম
- কতটা যাচাই হয়েছে: আংশিক

## 11. Deep Active Learning Approach to Adaptive Beamforming for mmWave Initial Alignment
- Authors, venue: F. Sohrabi, Z. Chen, W. Yu; ICASSP 2021 / arXiv
- Link: https://arxiv.org/abs/2012.13607 (link in 19_Reading_List_Links.txt)
- Priority 2, B. Adaptive beam: পটভূমি
- কী করেছে: DNN পরের beam বাছে, gridless AoA
- আমাদের সাথে সম্পর্ক: একটা path, এক প্রান্ত
- কোন অংশ পড়বেন: Sec. V gridless
- কতটা যাচাই হয়েছে: আংশিক

## 12. Training Beam Sequence Design for Millimeter-Wave MIMO Systems: A POMDP Framework
- Authors, venue: J. Seo, Y. Sung, G. Lee, D. Kim; IEEE TSP 64(5), 2016
- Link: https://doi.org/10.1109/TSP.2015.2496241 (manual download (BUET access))
- Priority 2, B. Adaptive beam: পটভূমি
- কী করেছে: Beam ক্রমকে POMDP হিসেবে দেখে; ২ path
- আমাদের সাথে সম্পর্ক: Learning নেই; শুধু Tx adaptive
- কোন অংশ পড়বেন: Problem formulation
- কতটা যাচাই হয়েছে: সারাংশ পড়া

## 13. Novel Active Sensing and Inference for mmWave Beam Alignment Using Single RF Chain Systems
- Authors, venue: R. R. Pote, B. D. Rao; arXiv 2024
- Link: https://arxiv.org/abs/2404.07604 (link in 19_Reading_List_Links.txt)
- Priority 2, B. Adaptive beam: পটভূমি
- কী করেছে: Posterior দেখে beam বাছে
- আমাদের সাথে সম্পর্ক: Learning নেই; একটা প্রধান path
- কোন অংশ পড়বেন: ভূমিকা, future work (multipath)
- কতটা যাচাই হয়েছে: সারাংশ পড়া

## 14. Deep Sequential Beamformer Learning for Multipath Channels in Mmwave Communication Systems
- Authors, venue: A. Sant, A. Abdi, J. Soriaga; ICASSP 2022
- Link: https://doi.org/10.1109/ICASSP43922.2022.9746028 (manual download (BUET access))
- Priority 2, B. Adaptive beam: পটভূমি
- কী করেছে: DNN দিয়ে ধারাবাহিক beam, multipath
- আমাদের সাথে সম্পর্ক: Receiver দিক; কোণ দেয় না
- কোন অংশ পড়বেন: BUET access দিয়ে পুরোটা
- কতটা যাচাই হয়েছে: শুধু abstract

## 15. Active Sensing for Reciprocal MIMO Channels
- Authors, venue: T. Jiang, W. Yu; IEEE TSP 2024
- Link: https://arxiv.org/abs/2403.00134 (link in 19_Reading_List_Links.txt)
- Priority 3, B. Adaptive beam: পটভূমি
- কী করেছে: দুই প্রান্তে learned precoder/combiner
- আমাদের সাথে সম্পর্ক: কোণ দেয় না
- কোন অংশ পড়বেন: ভূমিকা
- কতটা যাচাই হয়েছে: আংশিক

## 16. Sequential Learning of CSI for MmWave Initial Alignment
- Authors, venue: N. Ronquillo, S.-E. Chiu, T. Javidi; arXiv 2019
- Link: https://arxiv.org/abs/1912.12738 (link in 19_Reading_List_Links.txt)
- Priority 3, B. Adaptive beam: পটভূমি
- কী করেছে: Posterior matching (hiePM)
- আমাদের সাথে সম্পর্ক: একটা path
- কোন অংশ পড়বেন: hiePM ধারণা
- কতটা যাচাই হয়েছে: আংশিক

## 17. Deep-Learning-Based AoA and AoD Estimation in Analog Millimeter Wave MIMO Systems
- Authors, venue: D. Lloria et al.; IEEE TVT 75(6), 2026
- Link: https://doi.org/10.1109/TVT.2025.3637908 (PDF in PDF_papers)
- Priority 1, C. Base paper
- কী করেছে: U-Net/ResNet দিয়ে AoA/AoD; পুরো ২৫৬ beam sweep
- আমাদের সাথে সম্পর্ক: Adaptive নয়। আমাদের benchmark
- কোন অংশ পড়বেন: System model ও ফলাফলের table
- কতটা যাচাই হয়েছে: পুরো পড়া (PDF আছে)

## 18. Fine-tuned U-Net under phase errors (পুরো শিরোনাম DOI-তে)
- Authors, venue: Meneses-Albalá et al.; J. Supercomputing 82(3), 2026
- Link: https://doi.org/10.1007/s11227-026-08246-6 (PDF in PDF_papers)
- Priority 1, C. Base paper
- কী করেছে: Phase error-এ fine-tune করা U-Net
- আমাদের সাথে সম্পর্ক: Adaptive নয়
- কোন অংশ পড়বেন: Phase error setup
- কতটা যাচাই হয়েছে: পুরো পড়া

## 19. Newtonized Orthogonal Matching Pursuit: Frequency Estimation over the Continuum
- Authors, venue: B. Mamandipoor, D. Ramasamy, U. Madhow; IEEE TSP 64(19), 2016
- Link: https://arxiv.org/abs/1509.01942 (link in 19_Reading_List_Links.txt)
- Priority 1, D. NOMP ও classical
- কী করেছে: NOMP: gridless কোণ/frequency বের করা
- আমাদের সাথে সম্পর্ক: আমাদের decoder; অবশ্যই cite করতে হবে
- কোন অংশ পড়বেন: Algorithm ও Sec. VII (compressive)
- কতটা যাচাই হয়েছে: পুরো পড়া

## 20. CFAR based NOMP for Line Spectral Estimation and Detection
- Authors, venue: M. Xu et al.; IEEE TAES 2023
- Link: https://arxiv.org/abs/2210.10302 (link in 19_Reading_List_Links.txt)
- Priority 2, D. NOMP ও classical
- কী করেছে: Noise আর path সংখ্যা অজানা থাকলে NOMP
- আমাদের সাথে সম্পর্ক: পরে path সংখ্যা অজানা রাখলে লাগবে
- কোন অংশ পড়বেন: CFAR stopping rule
- কতটা যাচাই হয়েছে: study note থেকে

## 21. Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing
- Authors, venue: V. Monga, Y. Li, Y. C. Eldar; IEEE SPM 38(2), 2021
- Link: https://arxiv.org/abs/1912.10557 (link in 19_Reading_List_Links.txt)
- Priority 3, D. NOMP ও classical
- কী করেছে: Algorithm থেকে network বানানোর সাধারণ ধারণা
- আমাদের সাথে সম্পর্ক: লেখার ভাষা ও পটভূমি
- কোন অংশ পড়বেন: ভূমিকা
- কতটা যাচাই হয়েছে: study note থেকে

## 22. Channel Estimation in Broadband Millimeter Wave MIMO Systems with Few-Bit ADCs
- Authors, venue: J. Mo, P. Schniter, R. W. Heath; IEEE TSP 66(5), 2018
- Link: https://arxiv.org/abs/1610.02735 (link in 19_Reading_List_Links.txt)
- Priority 3, E. ADC ও hardware
- কী করেছে: কম-bit ADC-তে channel estimation
- আমাদের সাথে সম্পর্ক: ADC গল্পের মূল reference
- কোন অংশ পড়বেন: ভূমিকা, quantized likelihood
- কতটা যাচাই হয়েছে: study note থেকে

## 23. Line Spectrum Estimation and Detection with Few-bit ADCs: Theoretical Analysis and Generalized NOMP Algorithm (GNOMP)
- Authors, venue: J. Zhu et al.; IEEE TAES 62, 2026
- Link: https://arxiv.org/abs/2307.00491 (link in 19_Reading_List_Links.txt)
- Priority 3, E. ADC ও hardware
- কী করেছে: কম-bit data-র জন্য NOMP
- আমাদের সাথে সম্পর্ক: ADC-তে সবচেয়ে শক্ত classical
- কোন অংশ পড়বেন: Algorithm
- কতটা যাচাই হয়েছে: study note থেকে

## 24. SignalNet: A Low Resolution Sinusoid Decomposition and Estimation Network
- Authors, venue: R. M. Dreifuerst, R. W. Heath; IEEE TSP 70, 2022
- Link: https://arxiv.org/abs/2106.05490 (link in 19_Reading_List_Links.txt)
- Priority 3, E. ADC ও hardware
- কী করেছে: ১–৩ bit data-তে network
- আমাদের সাথে সম্পর্ক: ADC + NN
- কোন অংশ পড়বেন: Learning threshold
- কতটা যাচাই হয়েছে: study note থেকে

## 25. Analog-to-Digital Converter Survey and Analysis
- Authors, venue: R. H. Walden; IEEE JSAC 17(4), 1999
- Link: https://ieeexplore.ieee.org/ (manual download (BUET access))
- Priority 3, E. ADC ও hardware
- কী করেছে: ADC কী, bit বনাম speed
- আমাদের সাথে সম্পর্ক: পটভূমি; Xplore-এ শিরোনাম দিয়ে খুঁজুন
- কোন অংশ পড়বেন: ভূমিকা
- কতটা যাচাই হয়েছে: reference তথ্য যাচাই

## 26. A Multimode 28 GHz CMOS Fully Differential Beamforming IC for Phased Array Transceivers
- Authors, venue: Bhatta, Park, Baek, Kim; Sensors 23(13):6124, 2023
- Link: https://doi.org/10.3390/s23136124 (link in 19_Reading_List_Links.txt)
- Priority 3, E. ADC ও hardware
- কী করেছে: Phase error 3.2°, amplitude 0.6 dB (Table 1)
- আমাদের সাথে সম্পর্ক: বাস্তব hardware error-এর source
- কোন অংশ পড়বেন: Table 1
- কতটা যাচাই হয়েছে: পুরো পড়া

## 27. A 28 GHz GaN 6-Bit Phase Shifter MMIC with Continuous Tuning Calibration Technique
- Authors, venue: Seo, Lee, Lee, Shin; Sensors 24(4):1087, 2024
- Link: https://doi.org/10.3390/s24041087 (link in 19_Reading_List_Links.txt)
- Priority 3, E. ADC ও hardware
- কী করেছে: Phase error calibration-এর আগে 8.56°, পরে 1.08°
- আমাদের সাথে সম্পর্ক: বাস্তব hardware error-এর source
- কোন অংশ পড়বেন: ফলাফল অংশ
- কতটা যাচাই হয়েছে: পুরো পড়া

## Gap table

| কাজ | Adaptive | Learned | দুই প্রান্ত | Multipath | প্রতি path-এর AoA | প্রতি path-এর AoD | Gridless / Newton |
|---|---|---|---|---|---|---|---|
| Khirwadkar et al. 2025 | হ্যাঁ | হ্যাঁ | না | হ্যাঁ | হ্যাঁ | না | না |
| Zhang et al. SPAWC 2025 | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ | না | না | না |
| Jiang et al. 2023 | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ | না | না | না |
| Sun & Rappaport 2017 | হ্যাঁ | না | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ | আংশিক (Taylor) |
| Alkhateeb et al. 2014 | হ্যাঁ | না | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ | না |
| Cheng et al. 2024 | হ্যাঁ | হ্যাঁ | না | হ্যাঁ (multi-source) | হ্যাঁ | না | MUSIC |
| Sohrabi et al. 2022 | হ্যাঁ | হ্যাঁ | না | হ্যাঁ | হ্যাঁ | না | না |
| Active MIMO Sensing 2026 | হ্যাঁ | না | হ্যাঁ | হ্যাঁ (multi-target) | একটা কোণ | একটা কোণ | যাচাই হয়নি |
| Zhang, Dong, Kim 2022 | শুধু Rx | না | শুধু Rx adaptive | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ (atomic norm) |
| Lloria et al. 2026 (base) | না | হ্যাঁ | fixed sweep | হ্যাঁ | হ্যাঁ | হ্যাঁ | না |
| আমাদের প্রস্তাব (পরীক্ষা চলছে) | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ | হ্যাঁ (NOMP) |
