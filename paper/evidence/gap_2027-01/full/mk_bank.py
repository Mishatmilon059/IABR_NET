import os,sys; os.environ.setdefault('IABR2_SUITE','D:/ai_ml_project'); sys.path[:0]=['D:/ai_ml_project/IABR_v2_extracted/IABR_v2']
import numpy as np, iabr2_sim as S; o={}
for split,seed,N in(('val',840000,300),('test',850000,1000)):
    for snr in(-5,0,5,10,15):
        psi,phi,al=S.sample_paths(np.full(N,3),np.random.default_rng(seed+snr)); k=f'{split}_{snr}_'; o[k+'psi'],o[k+'phi'],o[k+'u'],o[k+'v'],o[k+'a']=psi,phi,np.pi*np.cos(psi),np.pi*np.cos(phi),al
np.savez_compressed('bank.npz',**o)
