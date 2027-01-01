"""Fresh confirmation scenes, never used before: seeds 860000+snr, 2000 per SNR. Validation part and old test part copied from bank.npz."""
import os,sys; os.environ.setdefault('IABR2_SUITE','D:/ai_ml_project'); sys.path[:0]=['D:/ai_ml_project/IABR_v2_extracted/IABR_v2']
import numpy as np, iabr2_sim as S; o=dict(np.load('bank.npz'))
for snr in(-5,0,5,10,15):
    psi,phi,al=S.sample_paths(np.full(2000,3),np.random.default_rng(860000+snr)); k=f'test2_{snr}_'; o[k+'psi'],o[k+'phi'],o[k+'u'],o[k+'v'],o[k+'a']=psi,phi,np.pi*np.cos(psi),np.pi*np.cos(phi),al
np.savez_compressed('bank2.npz',**o)
