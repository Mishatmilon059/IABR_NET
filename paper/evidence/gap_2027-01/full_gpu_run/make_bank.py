"""Already run; bank3.npz ships with the package. New scenes never used before (seeds 870000/880000 + snr). er/et are unit draws in [-1,1], multiplied by the max phase error."""
import os,sys; os.environ.setdefault('IABR2_SUITE','D:/ai_ml_project'); sys.path[:0]=['D:/ai_ml_project/IABR_v2_extracted/IABR_v2']
import numpy as np, iabr2_sim as S; o={}
for split,seed,N in(('val',880000,300),('test',870000,2000)):
    for snr in(-5,0,5,10,15):
        g=np.random.default_rng(seed+snr); psi,phi,al=S.sample_paths(np.full(N,3),g); k=f'{split}_{snr}_'
        o.update({k+'psi':psi,k+'phi':phi,k+'u':np.pi*np.cos(psi),k+'v':np.pi*np.cos(phi),k+'a':al,k+'er':g.uniform(-1,1,(N,16)),k+'et':g.uniform(-1,1,(N,16))})
np.savez_compressed('bank3.npz',**o)
