"""Confirmation run, classical side, on fresh scenes (bank2, split test2). Arms: the ones chosen earlier on validation (arms1.json) AND classical adaptive rules that
START from the network's learned first-round codebook (162 configs tuned on validation). The second group isolates 'learned codebook' from 'learned adaptation'."""
import sys,json,time,os
from dec import *
from multiprocessing import Pool
import classical_run as CR
Q=np.load('codebooks.npz'); cb={s:(np.exp(1j*Q[f'w{s}'])/4,np.exp(1j*Q[f'f{s}'])/4) for s in(0,1)}
CFG2=[(f'cb{s}-{k}',K,f,r) for s in(0,1) for k in('nomp','mf','sbl') for K in(3,4,6) for f in(.25,.5,.75) for r in(1,2,4)]
def job(a):
    split,snr,T,i,arms=a; B=CR.B; U,V,al=[B[f'{split}_{snr}_{q}'][i] for q in('u','v','a')]; s=np.sqrt(10**(-snr/10)/2); o=[]
    for c in arms:
        c=tuple(c)
        if c[0].startswith('cb'):
            g=np.random.default_rng([snr+50,T,i,{'val':0,'test2':2}[split],1000+CFG2.index(c)]); m=mk_meas(U,V,al,s,g); _,K,f,R=c; kind=c[0][4:]; T1=int(round(T*f)); W,F=[z[:T1] for z in cb[int(c[0][2])]]; y=m(W,F); left=T-T1
            for r in range(R):
                n_=left//(R-r); left-=n_
                uu,vv=nomp(y,W,F,K)[:2] if kind=='nomp' else (top(cmap(y,W,F),K,64,4) if kind=='mf' else top(sbl(y,W,F,2*s*s),K,32,2))
                a_,b_=point(uu,vv,n_); W=np.vstack([W,a_]); F=np.vstack([F,b_]); y=np.append(y,m(a_,b_))
            assert len(y)==T; e=nomp(y,W,F); o.append((e[0],e[1],quick_pd(e,U,V)))
        else: o.append(CR.job((split,snr,T,i,[c]))[0])
    return o
def main(small):
    os.makedirs('results',exist_ok=True); A1=json.load(open('arms1.json')); cfg=CFG2[::20] if small else CFG2
    with Pool(2 if small else os.cpu_count(),CR.init,('bank2.npz',)) as P:
        for snr,T in ([(5,32),(0,64)] if small else [(s,T) for s in(0,5,10,-5,15) for T in(32,64)]):
            t=time.time(); R=P.map(job,[('val',snr,T,i,cfg) for i in range(4 if small else 200)],chunksize=4); pd=np.array([[x[2] for x in r] for r in R]).mean(0)
            best=[cfg[j] for j in np.argsort(-pd)[:3]]; arms=[tuple(a) for a in A1[f'{snr}_{T}'] if not a[0].startswith('hier')]; arms=best+arms
            R=P.map(job,[('test2',snr,T,i,arms) for i in range(4 if small else 2000)],chunksize=4)
            np.savez_compressed(f'results/classical2_{snr}_{T}.npz',u=np.array([[x[0] for x in r] for r in R]),v=np.array([[x[1] for x in r] for r in R]),arms=np.array([json.dumps(a) for a in arms]))
            print('[RESULT]',snr,T,f'{time.time()-t:.0f}s',{json.dumps(a):round(float(np.mean([r[j][2] for r in R])),3) for j,a in enumerate(arms)},flush=True)
if __name__=='__main__': main(len(sys.argv)>1); print('DONE')
