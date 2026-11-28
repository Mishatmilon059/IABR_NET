# -*- coding: utf-8 -*-
"""Builds the Bangla head-to-head report (HTML with inline SVG) -> PDF via Edge headless. All numbers come from the verified project files."""
import subprocess, os, sys

OUT_DIR = 'D:/ai_ml_project/paper/explainer'
HTML = 'C:/Users/Milon/iabr_deep_research_cache/report_bn/report.html'
PDF = OUT_DIR + '/IABR-Net_vs_Published_Papers_Bangla.pdf'

# ---------------- block diagram (SVG) ----------------
GRAY, BLUE, GREEN, ORANGE = '#e3e7ea', '#cfe3f5', '#d3efd9', '#fde7c7'


def box(x, y, w, h, fill, title, sub=''):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="#2b3a45" stroke-width="1.4"/>'
    s += f'<text x="{x + w / 2}" y="{y + 22}" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#13222d">{title}</text>'
    for k, ln in enumerate(sub.split('|')):
        s += f'<text x="{x + w / 2}" y="{y + 40 + 14 * k}" text-anchor="middle" font-size="10.5" fill="#2b3a45">{ln}</text>'
    return s


def arrow(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#2b3a45" stroke-width="2" marker-end="url(#ah)"/>'


svg = ['<svg viewBox="0 0 760 520" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Nirmala UI, Segoe UI, sans-serif">',
       '<defs><marker id="ah" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#2b3a45"/></marker></defs>']
# row 1
svg.append(box(10, 10, 150, 66, GRAY, 'Input Y', 'beam measurements|2 x 16 x 16 (Re, Im)'))
svg.append(arrow(160, 43, 190, 43))
svg.append(box(190, 10, 170, 66, GRAY, '1. Antenna-domain', 'H~ = W Y F^H (fixed, exact)|beam grid -> antenna grid'))
svg.append(arrow(360, 43, 390, 43))
svg.append(box(390, 10, 190, 66, BLUE, '2. IABC corrector', 'per-antenna phase/gain estimate|Hc = H~ x c_r x c_t  (458 params)'))
svg.append(arrow(580, 43, 610, 43))
svg.append(box(605, 10, 150, 66, GRAY, '3. Prepare', 'RMS norm, 3 x 16 x 16|(Re, Im, log-power)'))
svg.append(arrow(680, 76, 680, 110))
# row 2 (right to left)
svg.append(box(610, 110, 140, 78, BLUE, '4. Stem conv', '3x3, circular padding|-> 32 x 16 x 16'))
svg.append(arrow(610, 149, 580, 149))
svg.append(box(390, 110, 190, 78, BLUE, '5. 10 x SE-ResBlock', '2 conv 3x3 + BatchNorm|+ squeeze-excitation + skip|32 channels'))
svg.append(arrow(390, 149, 360, 149))
svg.append(box(190, 110, 170, 78, BLUE, '6. Heatmap head', '1x1 conv x2 -> 4 x 16 x 16|pixel shuffle -> 32 x 32|sigmoid'))
svg.append(arrow(190, 149, 160, 149))
svg.append(box(10, 110, 150, 78, GRAY, '7. Peak picking', 'top-3 local maxima (3x3)|-> 3 seeds (u, v)'))
svg.append(arrow(85, 188, 85, 222))
# row 3
svg.append(box(10, 222, 190, 92, GREEN, '8. Refinement (classical)', 'Newton: 4 steps per path|cyclic: 3 rounds, 2 steps|least-squares gains'))
svg.append(arrow(200, 268, 230, 268))
svg.append(box(230, 222, 170, 92, ORANGE, '9. Self-calibration', 'optional, gated|alternating least squares|removes residual array errors'))
svg.append(arrow(400, 268, 430, 268))
svg.append(box(430, 222, 160, 92, GRAY, '10. Angles', 'u = pi cos(psi), v = pi cos(phi)|psi = arccos(u/pi)|phi = arccos(v/pi)'))
svg.append(arrow(590, 268, 620, 268))
svg.append(box(620, 222, 130, 92, GRAY, 'Output', 'AoA, AoD|for each of L = 3 paths'))
# legend + counts
svg.append('<rect x="10" y="350" width="740" height="150" rx="9" fill="#fafafa" stroke="#9aa7b1"/>')
lg = [(GRAY, 'Fixed step'), (BLUE, 'Learned (CNN, IABC)'), (GREEN, 'Classical refinement'), (ORANGE, 'Optional classical')]
for k, (c, t) in enumerate(lg):
    svg.append(f'<rect x="{25 + k * 180}" y="364" width="16" height="16" fill="{c}" stroke="#2b3a45"/><text x="{47 + k * 180}" y="377" font-size="11.5" fill="#13222d">{t}</text>')
facts = ['CNN (stages 2-6): 191,702 parameters in total (IABC 458 + trunk and head). U-Net of Paper 1: 31,261,441, ResNet: 466,321.',
         'Training: 48,000 steps, batch 256, focal loss on the 32 x 32 heatmap + 50 x MSE on the IABC target; Adam, cosine lr 1e-3 -> 1e-5.',
         'Training data: fresh synthetic scenes every step, L = 1..9, SNR -15..24 dB, per-antenna phase <= 8 deg, gain <= 3 dB (20% clean).',
         'Test: official bank of the benchmark authors, L = 3, SNR -10..25 dB, 8000 scenes. Stages 7-10 have no learned parameters.']
for k, t in enumerate(facts):
    svg.append(f'<text x="25" y="{404 + 21 * k}" font-size="11" fill="#13222d">{t}</text>')
svg.append('</svg>')
DIAGRAM = '\n'.join(svg)

# ---------------- per-SNR line chart ----------------
snr = [-10, -5, 0, 5, 10, 15, 20, 25]
series = {'NOMP': ([.2618, .5063, .6907, .8198, .8993, .9448, .9662, .9758], '#555555', '6 3'),
          'IABR-Net (all-neural)': ([.2613, .5038, .6858, .8153, .8882, .9360, .9532, .9625], '#0072B2', ''),
          'U-Net': ([.2225, .4708, .6788, .8129, .8885, .9244, .9440, .9508], '#D55E00', ''),
          'ResNet': ([.2040, .4366, .6393, .7789, .8623, .8989, .9253, .9376], '#009E73', '')}
W, H, L, R, T, B = 620, 300, 55, 15, 15, 40


def px(i): return L + (W - L - R) * i / 7


def py(v): return T + (H - T - B) * (1 - (v - .15) / (1.0 - .15))


ch = [f'<svg viewBox="0 0 {W} {H + 40}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Nirmala UI, Segoe UI, sans-serif">']
for v in [.2, .4, .6, .8, 1.0]:
    ch.append(f'<line x1="{L}" y1="{py(v)}" x2="{W - R}" y2="{py(v)}" stroke="#d8dde1"/><text x="{L - 6}" y="{py(v) + 4}" text-anchor="end" font-size="11">{v:.1f}</text>')
for i, s in enumerate(snr):
    ch.append(f'<text x="{px(i)}" y="{H - B + 18}" text-anchor="middle" font-size="11">{s}</text>')
ch.append(f'<text x="{(L + W - R) / 2}" y="{H - B + 36}" text-anchor="middle" font-size="12">SNR (dB)</text>')
ch.append(f'<text x="14" y="{(T + H - B) / 2}" font-size="12" transform="rotate(-90 14 {(T + H - B) / 2})" text-anchor="middle">Pd</text>')
for name, (vals, col, dash) in series.items():
    pts = ' '.join(f'{px(i):.1f},{py(v):.1f}' for i, v in enumerate(vals))
    ch.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4" stroke-dasharray="{dash}"/>')
    for i, v in enumerate(vals):
        ch.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="3" fill="{col}"/>')
for k, (name, (vals, col, dash)) in enumerate(series.items()):
    ch.append(f'<line x1="{L + 4 + k * 140}" y1="{H + 14}" x2="{L + 26 + k * 140}" y2="{H + 14}" stroke="{col}" stroke-width="2.6" stroke-dasharray="{dash}"/><text x="{L + 31 + k * 140}" y="{H + 18}" font-size="10.5">{name}</text>')
ch.append('</svg>')
CHART = '\n'.join(ch)

CSS = '''
@page { size: A4; margin: 14mm 14mm 14mm 14mm; }
body { font-family: "Nirmala UI", "Segoe UI", sans-serif; font-size: 11.3pt; line-height: 1.55; color: #13222d; }
h1 { font-size: 20pt; color: #0b3c5d; margin: 0 0 4px 0; }
h2 { font-size: 14pt; color: #0b3c5d; border-bottom: 2px solid #0b3c5d; padding-bottom: 2px; margin: 18px 0 8px 0; page-break-after: avoid; }
h3 { font-size: 12pt; color: #0b3c5d; margin: 12px 0 4px 0; page-break-after: avoid; }
.sub { color: #44525d; font-size: 10.5pt; margin-bottom: 10px; }
.box { background: #eaf4fb; border: 1.2px solid #0b3c5d; border-radius: 8px; padding: 8px 12px; margin: 8px 0 10px 0; page-break-inside: avoid; }
.warn { background: #fff4e0; border-color: #b36b00; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px 0; font-size: 10pt; page-break-inside: avoid; }
th, td { border: 1px solid #8d99a3; padding: 4px 6px; vertical-align: top; }
th { background: #d9e8f2; }
td.n, th.n { text-align: center; }
.best { background: #e3f5e8; font-weight: bold; }
.cap { font-size: 9.5pt; color: #44525d; margin: 2px 0 10px 0; }
ul { margin: 4px 0 8px 18px; padding: 0; } li { margin-bottom: 3px; }
.small { font-size: 9.5pt; color: #44525d; }
.pb { page-break-before: always; }
'''

HTML_DOC = f'''<!doctype html><html lang="bn"><head><meta charset="utf-8"><title>IABR-Net vs published papers</title><style>{CSS}</style></head><body>

<h1>IABR-Net বনাম প্রকাশিত দুই paper: head-to-head তুলনা</h1>
<div class="sub">Architecture, ফলাফল এবং মডেলের প্রতিটি অংশের প্রভাব &nbsp;|&nbsp; Mishat Hasan Milon, Khalid Mehebub, Khondokar Asif Zaman &nbsp;|&nbsp; Dept. of EEE, BUET</div>

<div class="box"><b>সারসংক্ষেপ</b>
<ul>
<li>আমাদের IABR-Net (CNN heatmap + physics-based refinement) <b>প্রকাশিত U-Net-কে ছাড়িয়ে গেছে</b>: Pd <b>0.7503</b> বনাম 0.7366 (+0.0137), ResNet-কে (0.7103) প্রায় +0.040। Ideal hardware এবং phase error ±1°, ±2°, ±5° সব অবস্থায় একই ধারা, প্রতিটি পার্থক্যের confidence interval 0-কে বাদ দেয়।</li>
<li>Parameter সংখ্যা <b>প্রায় ১৬০ গুণ কম</b>: ১,৯১,৭০২ বনাম ৩,১২,৬১,৪৪১ (U-Net)।</li>
<li>Strict Pd-তে পার্থক্য আরও বড় (প্রায় +0.05), কারণ U-Net কিছু scene-এ পুরো path সংখ্যা দিতে পারে না আর paper-style Pd সেই scene বাদ দেয়।</li>
<li><b>Classical NOMP (0.7581) আমাদের এবং প্রকাশিত দুই network-এর সবার চেয়েই এগিয়ে।</b> দুই paper-ই NOMP-এর সাথে তুলনা করেনি। আমরা এটা গোপন করছি না।</li>
<li>সবচেয়ে বড় দুর্বলতা: ৫° ব্যবধানের কাছাকাছি দুটি path (Pd 0.528 বনাম U-Net 0.869)।</li>
</ul></div>

<h2>১. তুলনার দুটি paper</h2>
<table>
<tr><th></th><th>Paper 1 (base)</th><th>Paper 2 (impairment)</th></tr>
<tr><td><b>Reference</b></td><td>Lloria, Roger, Botella-Mascarell, Cobos. “Deep-Learning-Based AoA and AoD Estimation in Analog mmWave MIMO Systems.” <i>IEEE Trans. Veh. Technol.</i> 75(6):10200–10210, 2026. doi:10.1109/TVT.2025.3637908</td><td>Meneses-Albalá, Villaescusa, Badía, León, Botella-Mascarell, Roger. “Energy and robustness trade-offs in adaptive neural mmWave channel estimation on edge devices.” <i>J. Supercomputing</i> 82(3), art. 112, 2026. doi:10.1007/s11227-026-08246-6</td></tr>
<tr><td><b>কী করেছে</b></td><td>Beam-space observation থেকে Gaussian heatmap, তারপর blob detection। U-Net (৩.১২ কোটি parameter) ও ResNet (৪.৬৬ লক্ষ)। Ideal hardware এবং phase error সহ।</td><td>Phase error-এর জন্য fine-tuned U-Net এবং edge device-এ energy তুলনা।</td></tr>
<tr><td><b>আমাদের তুলনা</b></td><td><b>সরাসরি।</b> ওদের official test set (৮০০০ scene, L = 3, SNR −10…25 dB), একই metric। ওদের official weights আমরা port করেছি। Port-এর Pd ওদের নিজেদের ছাপা সংখ্যার সাথে মিলেছে (পার্থক্য সর্বোচ্চ ০.০০০৪; ResNet ও U-Net দুটোর জন্য)।</td><td><b>শুধু ছাপা সংখ্যার পাশে।</b> ওদের weights public নয় এবং test set আলাদা। তাই আমরা ওদের বিরুদ্ধে ranking করিনি।</td></tr>
<tr><td><b>Impairment setup</b></td><td>প্রতি antenna-য় আলাদা uniform phase error [−δ, +δ], codebook-এ, δ = ০°, ১°, ২°, ৫°। আমরা একই model-এ নতুন random draw করেছি, তাই মিল sampling noise (প্রায় ±০.০১) পর্যন্ত।</td><td>একই phase-error model। Gain error কোনো paper-এ নেই; সেটা আমাদের নিজস্ব extension।</td></tr>
</table>

<h2>২. Architecture: ধাপে ধাপে block diagram</h2>
{DIAGRAM}
<div class="cap">চিত্র ১: IABR-Net-এর পুরো pipeline। নীল = learned অংশ, সবুজ = classical refinement, ধূসর = fixed গাণিতিক ধাপ, কমলা = optional classical ধাপ।</div>

<h3>প্রতিটি ধাপের কাজ</h3>
<table>
<tr><th class="n">ধাপ</th><th>কী ঢোকে → কী বের হয়</th><th>কী করে</th><th class="n">Learned?</th></tr>
<tr><td class="n">1</td><td>Y (16×16) → H~ (16×16)</td><td>Codebook unitary হওয়ায় beam grid থেকে antenna grid-এ সরাসরি রূপান্তর: H~ = W Y F<sup>H</sup>। কোনো তথ্য হারায় না।</td><td class="n">না</td></tr>
<tr><td class="n">2</td><td>H~ → Hc</td><td>IABC প্রতি antenna-র phase ও gain error আন্দাজ করে এবং ঠিক করে। যে অংশ আন্দাজ করা অসম্ভব (গড় মান ও linear ramp) তা বাদ দেওয়া হয়।</td><td class="n">হ্যাঁ (458)</td></tr>
<tr><td class="n">3</td><td>Hc → ৩×১৬×১৬</td><td>আবার beam grid-এ, RMS দিয়ে normalise; তিনটি channel: real, imaginary, log-power।</td><td class="n">না</td></tr>
<tr><td class="n">4–5</td><td>৩×১৬×১৬ → ৩২×১৬×১৬</td><td>Stem conv, তারপর ১০টি SE-Residual block। Circular padding (beam index periodic) এবং squeeze-excitation (channel weight)।</td><td class="n">হ্যাঁ</td></tr>
<tr><td class="n">6</td><td>৩২×১৬×১৬ → ৩২×৩২ heatmap</td><td>দুটি ১×১ conv ও pixel shuffle; প্রতিটি পিক্সেল = ওই জায়গায় path থাকার সম্ভাবনা।</td><td class="n">হ্যাঁ</td></tr>
<tr><td class="n">7</td><td>Heatmap → ৩টি (u, v)</td><td>সবচেয়ে উজ্জ্বল ৩টি local maximum, শুরুর আন্দাজ হিসেবে।</td><td class="n">না</td></tr>
<tr><td class="n">8</td><td>৩ seed → ৩টি পরিমার্জিত (u, v)</td><td>NOMP-type refinement: প্রতি path-এ ৪টি Newton step, তারপর ৩ round cyclic পুনর্মার্জন (অন্য path বাদ দিয়ে), least-squares gain।</td><td class="n">না</td></tr>
<tr><td class="n">9</td><td>→ সংশোধিত (u, v)</td><td>Optional self-calibration: alternating least squares, শুধু fit ভালো থাকলে চালু।</td><td class="n">না</td></tr>
<tr><td class="n">10</td><td>(u, v) → (AoA, AoD)</td><td>ψ = arccos(u/π), φ = arccos(v/π)।</td><td class="n">না</td></tr>
</table>
<div class="box warn"><b>মনে রাখুন:</b> ধাপ ৮ (Newton + cyclic) NOMP থেকে আসা। এটা আমাদের নতুন আবিষ্কার নয়, Mamandipoor, Ramasamy ও Madhow (IEEE TSP, 2016) থেকে নেওয়া। Paper-এ এই ঋণ স্পষ্ট করে লিখতে হবে।</div>

<h2>৩. ফলাফল: প্রকাশিত paper-এর সাথে head-to-head</h2>
<h3>৩.১ চারটি অবস্থায় Pd (৮০০০ scene, SNR −10…25 dB-এর গড়)</h3>
<table>
<tr><th>অবস্থা</th><th class="n">U-Net<br>(Paper 1)</th><th class="n">ResNet<br>(Paper 1)</th><th class="n">IABR-Net<br>(আমরা)</th><th class="n">পার্থক্য vs U-Net<br>[95% CI]</th><th class="n">Strict Pd পার্থক্য</th><th class="n">NOMP<br>(classical)</th></tr>
<tr><td>Ideal hardware</td><td class="n">0.7366</td><td class="n">0.7103</td><td class="n best">0.7503</td><td class="n">+0.0137 [+0.0102, +0.0171]</td><td class="n">+0.0563</td><td class="n">0.7581</td></tr>
<tr><td>Phase ±১°</td><td class="n">0.7359</td><td class="n">0.7115</td><td class="n best">0.7493</td><td class="n">+0.0134 [+0.0101, +0.0167]</td><td class="n">+0.0514</td><td class="n">0.7573</td></tr>
<tr><td>Phase ±২°</td><td class="n">0.7335</td><td class="n">0.7105</td><td class="n best">0.7422</td><td class="n">+0.0087 [+0.0052, +0.0122]</td><td class="n">+0.0527</td><td class="n">0.7515</td></tr>
<tr><td>Phase ±৫°</td><td class="n">0.7277</td><td class="n">0.7020</td><td class="n best">0.7412</td><td class="n">+0.0135 [+0.0102, +0.0168]</td><td class="n">+0.0466</td><td class="n">0.7468</td></tr>
</table>
<div class="cap">Paired bootstrap (২০০০ resample, SNR group-এর ভেতরে)। সবুজ = দুই paper-এর network-এর মধ্যে সেরা। RMSE (ideal): IABR-Net 0.333°, U-Net 0.361°, ResNet 0.376°। দুই paper-এর classical baseline TSDCE ও DFT-CEA আমরা নতুন করে বানাইনি।</div>

<h3>৩.২ Paper 2-এর ছাপা সংখ্যার পাশে (ranking নয়)</h3>
<table>
<tr><th>Phase error</th><th class="n">Paper 2: fine-tuned U-Net (ছাপা গড় Pd)</th><th class="n">আমাদের IABR-Net</th></tr>
<tr><td>±১°</td><td class="n">0.736</td><td class="n">0.749</td></tr>
<tr><td>±২°</td><td class="n">0.731</td><td class="n">0.742</td></tr>
<tr><td>±৫°</td><td class="n">0.729</td><td class="n">0.741</td></tr>
</table>
<div class="cap">Paper 2-এর test set আমাদের থেকে আলাদা এবং weights public নয়, তাই এটা শুধু সংখ্যার পাশাপাশি রাখা, ranking দাবি নয়। আমাদের network একবারই train হয়েছে (phase ≤ ৮° পর্যন্ত), প্রতি condition-এর জন্য আলাদা adapt করা হয়নি, অথচ Paper 2-এর U-Net প্রতিটির জন্য fine-tuned।</div>

<h3>৩.৩ SNR অনুযায়ী (ideal hardware, official bank)</h3>
{CHART}
<div class="cap">চিত্র ২: Pd বনাম SNR। আমাদের all-neural সংস্করণ (CNN + learned decoder) U-Net-এর ওপরে, তবে পার্থক্য significant শুধু −১০, −৫, ১৫, ২০ ও ২৫ dB-এ; ০, ৫ ও ১০ dB-এ significant নয় (১০ dB-এ U-Net প্রায় সমান)। NOMP সবার ওপরে, বিশেষ করে উচ্চ SNR-এ (২৫ dB-এ 0.976 বনাম 0.963)। ResNet সবার নিচে।</div>

<h2>৪. মডেলের কোন অংশ কেমন প্রভাব ফেলে</h2>
<table>
<tr><th>Variant</th><th class="n">Ideal<br>(৮০০০)</th><th class="n">Phase ৫°<br>(৮০০০)</th><th class="n">Gain ৪ dB*<br>(৫০০)</th><th class="n">Phase ১৫°*<br>(৫০০)</th><th class="n">L = ৮<br>(৫০০)</th><th class="n">দুই path<br>৫° ব্যবধান (৫০০)</th></tr>
<tr><td><b>IABR-Net (পূর্ণ)</b></td><td class="n">0.750</td><td class="n">0.741</td><td class="n">0.911</td><td class="n">0.867</td><td class="n">0.834</td><td class="n">0.528</td></tr>
<tr><td>Self-calibration ছাড়া</td><td class="n">0.746</td><td class="n">0.736</td><td class="n">0.887</td><td class="n">0.855</td><td class="n">0.826</td><td class="n">0.492</td></tr>
<tr><td>Refinement-এ IABC বাদ</td><td class="n">0.752</td><td class="n">0.743</td><td class="n">0.910</td><td class="n">0.868</td><td class="n">0.834</td><td class="n">0.554</td></tr>
<tr><td>Network ছাড়া (FFT seed)</td><td class="n">0.758</td><td class="n">0.748</td><td class="n">0.895</td><td class="n">0.873</td><td class="n">0.865</td><td class="n">0.943</td></tr>
<tr><td>শুধু network (refinement ছাড়া)</td><td class="n">0.451</td><td class="n">0.448</td><td class="n">0.478</td><td class="n">0.492</td><td class="n">0.469</td><td class="n">0.444</td></tr>
<tr><td>U-Net (Paper 1)</td><td class="n">0.737</td><td class="n">0.728</td><td class="n">0.813</td><td class="n">0.845</td><td class="n">0.823</td><td class="n">0.869</td></tr>
</table>
<div class="cap">* = training range-এর বাইরে। প্রথম দুই কলাম ৮০০০ scene, বাকিগুলো ৫০০ scene, ১৫ dB। প্রতিটি variant একই trained network ব্যবহার করে, আলাদাভাবে retrain করা নয়।</div>

<h3>প্রতিটি অংশ থেকে কী শিখলাম</h3>
<ul>
<li><b>CNN heatmap একা (0.451):</b> ঠিক জায়গা খুঁজে পায় কিন্তু যথেষ্ট সূক্ষ্ম নয়। একটি heatmap cell broadside-এ ৩.৬° চওড়া, অথচ সহনসীমা ১°। তাই শুধু network-এর Pd কম।</li>
<li><b>Newton + cyclic refinement (0.451 → 0.750):</b> সবচেয়ে বড় লাভ, প্রায় +0.30। Network seed দেয়, refinement নির্ভুল করে।</li>
<li><b>IABC (প্রায় ০ প্রভাব):</b> refinement-এ বাদ দিলে ideal-এ 0.752 বনাম 0.750, বাকি অবস্থায়ও প্রায় একই। Realistic ছোট error-এ এটার কোনো লাভ দেখা যায়নি, তাই এটা আমাদের main claim-এর কারণ নয়।</li>
<li><b>Self-calibration (+0.004 থেকে +0.036):</b> ideal-এ +0.004, gain error ৪ dB-তে +0.024, কাছাকাছি path-এ +0.036। Error যত বড়, লাভ তত বেশি।</li>
<li><b>Network seed বনাম সাধারণ FFT seed:</b> ideal-এ network seed সামান্য খারাপ (0.750 বনাম 0.758) এবং L = ৮-এ খারাপ (0.834 বনাম 0.865)। <b>৫° ব্যবধানের path-এ অনেক খারাপ (0.528 বনাম 0.943)।</b> শুধু gain error ৪ dB-এ network seed ভালো (0.911 বনাম 0.895)।</li>
</ul>

<h2>৫. সৎ মূল্যায়ন</h2>
<div class="box"><b>যা বলা যাবে</b>
<ul>
<li>একই benchmark ও একই metric-এ আমাদের IABR-Net প্রকাশিত U-Net ও ResNet-কে ছাড়িয়ে যায়, ১৬০ গুণ কম parameter নিয়ে, ideal ও phase error ±১°, ±২°, ±৫° সব অবস্থায়।</li>
<li>পার্থক্য ছোট (+0.009 থেকে +0.014) কিন্তু statistically significant।</li>
</ul></div>
<div class="box warn"><b>যা বলা যাবে না, বা সতর্ক থাকতে হবে</b>
<ul>
<li>NOMP-এর চেয়ে ভালো, এটা বলা যাবে না। NOMP 0.7581, আমাদের 0.7503।</li>
<li>Paper 2-এর fine-tuned U-Net-কে হারিয়েছি, এটা বলা যাবে না। শুধু ছাপা সংখ্যার পাশে রাখা হয়েছে।</li>
<li>কাছাকাছি path (৫° ব্যবধান) এবং বহু path (L = ৮) আমাদের দুর্বলতা।</li>
<li>Gain error-এর setup আমাদের নিজস্ব, কোনো paper-এ নেই। Phase error-এর draw নতুন, তাই paper-এর সংখ্যার সাথে মিল শুধু sampling noise পর্যন্ত।</li>
</ul></div>

<h2>৬. অতিরিক্ত: low-resolution ADC (দুই paper-এ নেই)</h2>
<p>Paper দুটোতে ADC নেই, তাই সরাসরি তুলনা সম্ভব নয়। আমাদের পরীক্ষা শুধু classical method-এর সাথে (৪৫০ নতুন scene, SNR অজানা, Pd):</p>
<table>
<tr><th>Method</th><th class="n">১ bit</th><th class="n">২ bit</th><th class="n">৩ bit</th><th class="n">৪ bit</th></tr>
<tr><td>NOMP</td><td class="n">0.192</td><td class="n">0.329</td><td class="n">0.566</td><td class="n">0.753</td></tr>
<tr><td>আমাদের CNN একা</td><td class="n">0.343</td><td class="n">0.528</td><td class="n">0.588</td><td class="n">0.556</td></tr>
<tr><td>Quantizer-aware ML (classical, noise level জানা)</td><td class="n">0.438</td><td class="n">0.617</td><td class="n">0.743</td><td class="n">0.819</td></tr>
<tr><td><b>Hybrid: আমাদের CNN + quantizer ML</b></td><td class="n best">0.456</td><td class="n">0.615</td><td class="n">0.739</td><td class="n">0.810</td></tr>
</table>
<div class="cap">আমাদের CNN শুধু ১–২ bit-এ NOMP-এর চেয়ে ভালো। Hybrid শুধু ১ bit-এ quantizer ML-কে সামান্য ছাড়ায় (+0.018); অন্য bit-এ classical method-ই ভালো বা সমান। বেশিরভাগ লাভ আসে quantizer-aware likelihood থেকে (Mo, Schniter & Heath, IEEE TSP 2018; GNOMP, Zhu et al., IEEE TAES 2026), network থেকে নয়।</div>

<h2>Reference</h2>
<div class="small">
[1] Lloria et al., IEEE TVT 75(6):10200–10210, 2026. &nbsp; [2] Meneses-Albalá et al., J. Supercomputing 82(3), art. 112, 2026. &nbsp; [3] Mamandipoor, Ramasamy, Madhow, “Newtonized Orthogonal Matching Pursuit,” IEEE TSP 64(19):5066–5081, 2016. &nbsp; [4] Mo, Schniter, Heath, IEEE TSP 66(5), 2018. &nbsp; [5] Zhu, Zhang, Zhang, Fang, Qu, GNOMP, IEEE TAES 62, 2026. <br>
সব সংখ্যা প্রকল্পের verified result file থেকে (paper/evidence/deep_research, nn_decoder, adc_bits_test)। Paper 1-এর বিস্তারিত তুলনা: nn_decoder/REPORT.md।
</div>
</body></html>'''

os.makedirs(os.path.dirname(HTML), exist_ok=True)
open(HTML, 'w', encoding='utf-8').write(HTML_DOC)
edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
r = subprocess.run([edge, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={PDF}', 'file:///' + HTML], capture_output=True, text=True, timeout=180)
print(r.returncode, (r.stderr or '')[-200:])
print('pdf exists', os.path.exists(PDF), os.path.getsize(PDF) if os.path.exists(PDF) else 0)
