from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule
A='https://arxiv.org/abs/'; D='https://doi.org/'
G1,G2,G3,G4,G5='A. সবচেয়ে কাছের কাজ (gap)','B. Adaptive beam: পটভূমি','C. Base paper','D. NOMP ও classical','E. ADC ও hardware'
R=[ # priority, group, title, authors, venue, link, what, lacks/relation, what to read, check level
(1,G1,'Model-based Online Millimeter-wave Channel Sensing with Learned Empirical Priors','P. Khirwadkar, B. D. Rao, P. Pal','ICASSP 2025','https://par.nsf.gov/servlets/purl/10599162','RNN দিয়ে ধাপে ধাপে receive beam বাছে; multipath (K=4), প্রতি path-এর AoA; ৩২ antenna, ১৫ pilot','শুধু receiver দিক, AoD নেই, কোণ grid-এ (৬৪)। সবচেয়ে বিপজ্জনক: reviewer বলবে "এটারই দুই-প্রান্তের সংস্করণ"','পুরোটা; বিশেষ করে policy আর AoA error','পুরো পড়া'),
(1,G1,'Transformer Based Active Sensing for Generalizable Two-Sided Beam Alignment','Z. Zhang, W. Yu, J. Zhu, J. Evans','IEEE SPAWC 2025','https://www.comm.utoronto.ca/~weiyu/2025_SPAWC_David.pdf','দুই প্রান্তেই transformer beam বাছে; multipath ৩–১৫ path; 64x32','শুধু beamforming gain; কোনো AoA/AoD দেয় না','Architecture, ping-pong pilot, baseline','পুরো পড়া'),
(1,G1,'Active Sensing for Two-Sided Beam Alignment and Reflection Design Using Ping-Pong Pilots','T. Jiang, F. Sohrabi, W. Yu','IEEE JSAIT 2023',A+'2305.07130','দুই প্রান্তে LSTM, multipath (৩ path), 64x32','Beam দেয়, কোণ দেয় না; baseline OMP, NOMP নেই','System model, Sec. IV ফলাফল','আংশিক (HTML + সারাংশ)'),
(1,G1,'Millimeter Wave MIMO Channel Estimation Based on Adaptive Compressed Sensing','S. Sun, T. S. Rappaport','ICC Workshops 2017',A+'1703.08227','Adaptive, দুই প্রান্ত, ২–৬ path, প্রতি path-এর AoA/AoD','Learning নেই; Newton refinement নেই। আমাদের বাধ্যতামূলক baseline','Algorithm 1–3','আংশিক (HTML + সারাংশ)'),
(1,G1,'Active MIMO Sensing: Optimality Conditions and Exploration-Exploitation Tradeoff','N. Ghaddar, K. M. Attiah, W. Yu','arXiv 2026',A+'2604.17582','Tx ও Rx দুই beam-ই adaptive, একাধিক target','Learning নেই; monostatic, তাই আলাদা AoA/AoD নেই','ভূমিকা ও tradeoff অংশ','সারাংশ পড়া'),
(1,G1,'Deep Active Learning for mmWave Array-Based Multi-Source AoA Tracking','X. Cheng et al.','IEEE TWC 23(9), 2024',D+'10.1109/TWC.2024.3391850','DNN beam বাছে, MUSIC কোণ বের করে (একাধিক source)','শুধু AoA, tracking। "NN beam + classical decoder" ধারণাটা এখানে আছে, তাই ওটা একা novelty নয়','BUET access দিয়ে পুরোটা','শুধু abstract'),
(1,G1,'Active Sensing for Communications by Learning','F. Sohrabi, T. Jiang, W. Cui, W. Yu','IEEE JSAC 2022',A+'2112.04075','LSTM দিয়ে active sensing; ৬৪ antenna; ২–৩ path-ও দেখানো','এক প্রান্ত, AoA; baseline OMP, NOMP নেই','Sec. IV (AoA ফলাফল)','আংশিক (HTML + সারাংশ)'),
(2,G2,'Channel Estimation and Hybrid Precoding for Millimeter Wave Cellular Systems','A. Alkhateeb, O. El Ayach, G. Leus, R. W. Heath','IEEE JSTSP 2014',A+'1401.7426','Hierarchical beam দিয়ে adaptive search, multipath','Learning নেই, কোণ grid-এ। বাধ্যতামূলক baseline','Hierarchical codebook ও multipath algorithm','আংশিক'),
(2,G2,'MMV-Based Sequential AoA and AoD Estimation for Millimeter Wave MIMO Channels','W. Zhang, M. Dong, T. Kim','IEEE TCOM 70(6), 2022',A+'2204.07738','দুই ধাপে AoA তারপর AoD; gridless সংস্করণ আছে; ৪ path','Learning নেই; শুধু receive beam adaptive','দুই ধাপের algorithm','সারাংশ পড়া'),
(2,G2,'Direction Aided Multipath Channel Estimation for mmWave Systems','R. Koirala et al.','VTC2021-Spring',D+'10.1109/VTC2021-Spring51267.2021.9448770','Path-এর কোণ দেখে দুই প্রান্তের beam ধাপে ধাপে ঠিক করে + OMP','Learning নেই, gridless নয়','Beam refinement নিয়ম','আংশিক'),
(2,G2,'Deep Active Learning Approach to Adaptive Beamforming for mmWave Initial Alignment','F. Sohrabi, Z. Chen, W. Yu','ICASSP 2021 / arXiv',A+'2012.13607','DNN পরের beam বাছে, gridless AoA','একটা path, এক প্রান্ত','Sec. V gridless','আংশিক'),
(2,G2,'Training Beam Sequence Design for Millimeter-Wave MIMO Systems: A POMDP Framework','J. Seo, Y. Sung, G. Lee, D. Kim','IEEE TSP 64(5), 2016',D+'10.1109/TSP.2015.2496241','Beam ক্রমকে POMDP হিসেবে দেখে; ২ path','Learning নেই; শুধু Tx adaptive','Problem formulation','সারাংশ পড়া'),
(2,G2,'Novel Active Sensing and Inference for mmWave Beam Alignment Using Single RF Chain Systems','R. R. Pote, B. D. Rao','arXiv 2024',A+'2404.07604','Posterior দেখে beam বাছে','Learning নেই; একটা প্রধান path','ভূমিকা, future work (multipath)','সারাংশ পড়া'),
(2,G2,'Deep Sequential Beamformer Learning for Multipath Channels in Mmwave Communication Systems','A. Sant, A. Abdi, J. Soriaga','ICASSP 2022',D+'10.1109/ICASSP43922.2022.9746028','DNN দিয়ে ধারাবাহিক beam, multipath','Receiver দিক; কোণ দেয় না','BUET access দিয়ে পুরোটা','শুধু abstract'),
(3,G2,'Active Sensing for Reciprocal MIMO Channels','T. Jiang, W. Yu','IEEE TSP 2024',A+'2403.00134','দুই প্রান্তে learned precoder/combiner','কোণ দেয় না','ভূমিকা','আংশিক'),
(3,G2,'Sequential Learning of CSI for MmWave Initial Alignment','N. Ronquillo, S.-E. Chiu, T. Javidi','arXiv 2019',A+'1912.12738','Posterior matching (hiePM)','একটা path','hiePM ধারণা','আংশিক'),
(1,G3,'Deep-Learning-Based AoA and AoD Estimation in Analog Millimeter Wave MIMO Systems','D. Lloria et al.','IEEE TVT 75(6), 2026',D+'10.1109/TVT.2025.3637908','U-Net/ResNet দিয়ে AoA/AoD; পুরো ২৫৬ beam sweep','Adaptive নয়। আমাদের benchmark','System model ও ফলাফলের table','পুরো পড়া (PDF আছে)'),
(1,G3,'Fine-tuned U-Net under phase errors (পুরো শিরোনাম DOI-তে)','Meneses-Albalá et al.','J. Supercomputing 82(3), 2026',D+'10.1007/s11227-026-08246-6','Phase error-এ fine-tune করা U-Net','Adaptive নয়','Phase error setup','পুরো পড়া'),
(1,G4,'Newtonized Orthogonal Matching Pursuit: Frequency Estimation over the Continuum','B. Mamandipoor, D. Ramasamy, U. Madhow','IEEE TSP 64(19), 2016',A+'1509.01942','NOMP: gridless কোণ/frequency বের করা','আমাদের decoder; অবশ্যই cite করতে হবে','Algorithm ও Sec. VII (compressive)','পুরো পড়া'),
(2,G4,'CFAR based NOMP for Line Spectral Estimation and Detection','M. Xu et al.','IEEE TAES 2023',A+'2210.10302','Noise আর path সংখ্যা অজানা থাকলে NOMP','পরে path সংখ্যা অজানা রাখলে লাগবে','CFAR stopping rule','study note থেকে'),
(3,G4,'Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing','V. Monga, Y. Li, Y. C. Eldar','IEEE SPM 38(2), 2021',A+'1912.10557','Algorithm থেকে network বানানোর সাধারণ ধারণা','লেখার ভাষা ও পটভূমি','ভূমিকা','study note থেকে'),
(3,G5,'Channel Estimation in Broadband Millimeter Wave MIMO Systems with Few-Bit ADCs','J. Mo, P. Schniter, R. W. Heath','IEEE TSP 66(5), 2018',A+'1610.02735','কম-bit ADC-তে channel estimation','ADC গল্পের মূল reference','ভূমিকা, quantized likelihood','study note থেকে'),
(3,G5,'Line Spectrum Estimation and Detection with Few-bit ADCs: Theoretical Analysis and Generalized NOMP Algorithm (GNOMP)','J. Zhu et al.','IEEE TAES 62, 2026',A+'2307.00491','কম-bit data-র জন্য NOMP','ADC-তে সবচেয়ে শক্ত classical','Algorithm','study note থেকে'),
(3,G5,'SignalNet: A Low Resolution Sinusoid Decomposition and Estimation Network','R. M. Dreifuerst, R. W. Heath','IEEE TSP 70, 2022',A+'2106.05490','১–৩ bit data-তে network','ADC + NN','Learning threshold','study note থেকে'),
(3,G5,'Analog-to-Digital Converter Survey and Analysis','R. H. Walden','IEEE JSAC 17(4), 1999','https://ieeexplore.ieee.org/','ADC কী, bit বনাম speed','পটভূমি; Xplore-এ শিরোনাম দিয়ে খুঁজুন','ভূমিকা','reference তথ্য যাচাই'),
(3,G5,'A Multimode 28 GHz CMOS Fully Differential Beamforming IC for Phased Array Transceivers','Bhatta, Park, Baek, Kim','Sensors 23(13):6124, 2023',D+'10.3390/s23136124','Phase error 3.2°, amplitude 0.6 dB (Table 1)','বাস্তব hardware error-এর source','Table 1','পুরো পড়া'),
(3,G5,'A 28 GHz GaN 6-Bit Phase Shifter MMIC with Continuous Tuning Calibration Technique','Seo, Lee, Lee, Shin','Sensors 24(4):1087, 2024',D+'10.3390/s24041087','Phase error calibration-এর আগে 8.56°, পরে 1.08°','বাস্তব hardware error-এর source','ফলাফল অংশ','পুরো পড়া')]
wb=Workbook(); ws=wb.active; ws.title='Reading list'; F='Nirmala UI'
hd=['#','Priority (1 = আগে)','বিভাগ','Paper','Authors','Venue, year','Link','কী করেছে','আমাদের সাথে সম্পর্ক / কী নেই','কোন অংশ পড়বেন','আমি কতটা যাচাই করেছি','পড়া হয়েছে?','আপনার নোট']
W=[5,10,22,46,28,22,30,44,46,30,20,13,40]; thin=Border(*[Side(style='thin',color='D0D7DE')]*4)
R.sort(key=lambda r:(r[1],r[0])); ws.append(hd)
for i,r in enumerate(R,1): ws.append([i,r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9],'না',None])
n=len(R)+1; fills=dict(zip((G1,G2,G3,G4,G5),('FDE9E7','E8F1FB','E9F5EC','FFF6DD','F1ECF8')))
for row in ws.iter_rows(min_row=1,max_row=n,max_col=13):
    for c in row:
        c.border=thin; c.alignment=Alignment(wrap_text=True,vertical='center' if c.row==1 else 'top',horizontal='center' if c.column in(1,2,12) else None); c.font=Font(name=F,size=10,bold=c.row==1 or c.column==4,color='FFFFFF' if c.row==1 else '000000')
        if c.row==1: c.fill=PatternFill('solid',fgColor='1F3A5F')
        elif c.column==3: c.fill=PatternFill('solid',fgColor=fills[c.value])
        elif c.column in(12,13): c.fill=PatternFill('solid',fgColor='FFFFE5')
    if row[0].row>1: row[6].hyperlink=row[6].value; row[6].font=Font(name=F,size=10,color='0563C1',underline='single')
for i,w in enumerate(W): ws.column_dimensions['ABCDEFGHIJKLM'[i]].width=w
for r in range(2,n+1): ws.row_dimensions[r].height=62
ws.row_dimensions[1].height=34; ws.freeze_panes='E2'; ws.auto_filter.ref=f'A1:M{n}'
dv=DataValidation(type='list',formula1='"না,পড়ছি,হ্যাঁ"',allow_blank=False); ws.add_data_validation(dv); dv.add(f'L2:L{n}')
ws.conditional_formatting.add(f'L2:L{n}',FormulaRule(formula=['$L2="হ্যাঁ"'],fill=PatternFill('solid',bgColor='B7E1C0')))
ws.page_setup.orientation='landscape'; ws.page_setup.fitToWidth=1; ws.page_setup.fitToHeight=0; ws.sheet_properties.pageSetUpPr.fitToPage=True
g=wb.create_sheet('Gap table'); g.append(['কাজ','Adaptive','Learned','দুই প্রান্ত','Multipath','প্রতি path-এর AoA','প্রতি path-এর AoD','Gridless / Newton'])
Y,N,Q='হ্যাঁ','না','যাচাই হয়নি'
for r in [('Khirwadkar et al. 2025',Y,Y,N,Y,Y,N,N),('Zhang et al. SPAWC 2025',Y,Y,Y,Y,N,N,N),('Jiang et al. 2023',Y,Y,Y,Y,N,N,N),('Sun & Rappaport 2017',Y,N,Y,Y,Y,Y,'আংশিক (Taylor)'),('Alkhateeb et al. 2014',Y,N,Y,Y,Y,Y,N),('Cheng et al. 2024',Y,Y,N,'হ্যাঁ (multi-source)',Y,N,'MUSIC'),('Sohrabi et al. 2022',Y,Y,N,Y,Y,N,N),('Active MIMO Sensing 2026',Y,N,Y,'হ্যাঁ (multi-target)','একটা কোণ','একটা কোণ',Q),('Zhang, Dong, Kim 2022','শুধু Rx',N,'শুধু Rx adaptive',Y,Y,Y,'হ্যাঁ (atomic norm)'),('Lloria et al. 2026 (base)',N,Y,'fixed sweep',Y,Y,Y,N),('আমাদের প্রস্তাব (পরীক্ষা চলছে)',Y,Y,Y,Y,Y,Y,'হ্যাঁ (NOMP)')]: g.append(r)
for row in g.iter_rows():
    for c in row:
        c.border=thin; c.alignment=Alignment(wrap_text=True,vertical='center',horizontal=None if c.column==1 else 'center'); c.font=Font(name=F,size=10,bold=c.row in(1,g.max_row) or c.column==1,color='FFFFFF' if c.row==1 else '000000')
        if c.row==1: c.fill=PatternFill('solid',fgColor='1F3A5F')
        elif str(c.value).startswith(Y): c.fill=PatternFill('solid',fgColor='DDF2E1')
        elif c.value==N: c.fill=PatternFill('solid',fgColor='FBE3E1')
g.column_dimensions['A'].width=34; g.freeze_panes='B2'
for c in 'BCDEFGH': g.column_dimensions[c].width=20
h=wb.create_sheet('Guide'); T=[('কীভাবে ব্যবহার করবেন',None),('১','Reading list-এর হলুদ দুটো column (পড়া হয়েছে?, আপনার নোট) শুধু আপনি বদলাবেন।'),('২','Priority 1 আগে পড়ুন। শুরু: Lloria → NOMP → Sun & Rappaport → Khirwadkar → Zhang SPAWC।'),('৩','"কতটা যাচাই করেছি" column-এ abstract, আংশিক বা সারাংশ লেখা থাকলে cite করার আগে আসল PDF মিলিয়ে নিন।'),('৪','"প্রথম" দাবি করার আগে Cheng 2024 আর Sant 2022-এর পুরো PDF (BUET access) পড়তে হবে।'),('অগ্রগতি',None),('মোট paper',f"=COUNTA('Reading list'!D2:D{n})"),('পড়া শেষ',f"=COUNTIF('Reading list'!L2:L{n},\"হ্যাঁ\")"),('বাকি','=B8-B9'),]
for t in [('IABR-Net: পড়ার তালিকা',None)]+T: h.append(t)
for row in h.iter_rows():
    for c in row: c.font=Font(name=F,size=14 if c.row==1 else 11,bold=c.row==1 or row[1].value is None); c.alignment=Alignment(wrap_text=c.column==2,vertical='top',horizontal='left')
h.page_setup.orientation=g.page_setup.orientation='landscape'; h.page_setup.fitToHeight=g.page_setup.fitToHeight=0; h.sheet_properties.pageSetUpPr=g.sheet_properties.pageSetUpPr=ws.sheet_properties.pageSetUpPr; h.column_dimensions['A'].width=26; h.column_dimensions['B'].width=95
wb.calculation.fullCalcOnLoad=True; wb.save('D:/ai_ml_project/paper/IABR_Papers_To_Read.xlsx'); print(n-1)
