# START HERE: NotebookLM bundle for the IABR-Net / NOMP / low-resolution-ADC project

Created 2026-12-03. Everything in this folder is a source for ONE NotebookLM notebook.

## How to use
1. Open notebooklm.google.com -> New notebook.
2. Add source -> Upload: select all files 01 to 17 (.md) from this folder, and all PDFs in the PDF_papers folder (16 PDFs). That is about 35 sources; the limit is 50.
3. Add source -> Website: paste the URLs from 18_Source_Links.md (optional; keep the total under 50 sources).
4. Ask questions. Suggested first questions are below.

## What each file is
| File | Content |
|---|---|
| 01 | Project summary: all verified results (sections 1-14) and the decision log |
| 02 | Final research report with three candidate journal framings |
| 03 | Code audit of the original network and the NOMP limitations study |
| 04 | 1-4 bit ADC results with unknown SNR, ADC fine-tuning and its adversarial check |
| 05 | Verification, stress tests, IABC, all-neural pipeline vs published networks, severe-impairment fine-tuning |
| 06 | ADC papers: takeaways, positioning, baselines that must be beaten |
| 07-15 | One study note per ADC paper (GNOMP, Mo-Schniter-Heath, LoRD-Net, SignalNet, Hu-Sun-Zhang, VALSE-EP, Bussgang/Walden/Mo-Heath, NOMP/CFAR/GAMP/unrolling, sweep) |
| 16 | Literature surveys (about 100 verified references) |
| 17 | System model, equations and pipeline |
| 18 | Source links for web import |
| PDF_papers/ | The 16 PDFs of the project's reference collection, including the two base papers |

## Important caveats for anyone (or any AI) using these notes
- Numbers come from simulation on a 16x16 beam-sweep benchmark (Lloria et al., IEEE TVT 2026). Pd = fraction of angles estimated within 1 degree.
- On ideal hardware, classical NOMP (0.7581) beats every network. With 1-2-bit ADCs the network beats plain NOMP, but a classical quantizer-aware maximum-likelihood method is as good or better; the hybrid (network seeds + that method) wins only at 1 bit (+0.018).
- Quotes inside the study notes must be re-checked against the PDFs. Items marked UNVERIFIED were not opened in the original paper.
- Hardware error ranges: only the sourced values (Axiro F5288 datasheet, Bhatta 2023, Seo 2024, and the two base papers) are realistic; larger values were stress tests chosen by the authors.
- The commercial ADC bit depth of deployed 5G/6G equipment was NOT verified.

## Suggested first questions
1. Summarise the project in 10 lines for a supervisor who has not read any ADC paper.
2. Why does NOMP fail with a 1-bit ADC, and what does the quantizer-aware likelihood change?
3. Compare our results with Lloria et al. (U-Net, ResNet) and with Meneses-Albala et al. What was compared exactly, and what was not?
4. Which claims can we make in a paper, and which must we not make?
5. What are the closest published works to our 2-D (AoA, AoD) low-resolution-ADC setting, and what do they not cover?
6. Which baselines are still missing (GNOMP-2D, EM-VAMP seeding) and why do they matter?
7. Which hardware error values have a source, and which are our own assumptions?
