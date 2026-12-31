"""Classical arms: tune 81 adaptive configs per cell on validation, then run the best ones + hierarchical + reference arms on test. CPU only."""
import sys, json, time, os
from dec import *
from multiprocessing import Pool
B=None; OUT='results'
CFG=[(k,K,f,r) for k in('nomp','mf','sbl') for K in(3,4,6) for f in(.25,.5,.75) for r in(1,2,4)]
def job(a):
    split,snr,T,i,arms=a; U,V,al=[B[f'{split}_{snr}_{q}'][i] for q in('u','v','a')]; s=np.sqrt(10**(-snr/10)/2); o=[]
    for h,c in enumerate(arms):
        g=np.random.default_rng([snr+50,T,i,split=='test',CFG.index(c) if c in CFG else 200+len(c[0])]); m=mk_meas(U,V,al,s,g)
        if c[0] in('nomp','mf','sbl'): e=classical(m,T,g,*c,2*s*s)
        elif c[0]=='hier-full': e=hier(m,T,'full')
        elif c[0]=='hier-point': e=hier(m,T,'point')
        elif c[0]=='random': W,F=rnd(T,g),rnd(T,g); e=nomp(m(W,F),W,F)
        elif c[0]=='oracle': W,F=rnd(T//2,g),rnd(T//2,g); a_,b_=point(U,V,T//2); W,F=np.vstack([W,a_]),np.vstack([F,b_]); e=nomp(m(W,F),W,F)
        elif c[0]=='fullsweep256':
            D=np.exp(-1j*np.outer(n,2*np.pi*np.arange(16)/16)).T/4; W,F=np.repeat(D,16,0),np.tile(D,(16,1)); e=nomp(m(W,F),W,F)
        o.append((e[0],e[1],quick_pd(e,U,V)))
    return o
def init(p): global B; B=dict(np.load(p))
def main(bank,nval,ntest,cells,cfg):
    os.makedirs(OUT,exist_ok=True)
    with Pool(os.cpu_count() if len(sys.argv)<3 else 2,init,(bank,)) as P:
        for snr,T in cells:
            t=time.time(); R=P.map(job,[('val',snr,T,i,cfg) for i in range(nval)],chunksize=4); pd=np.array([[x[2] for x in r] for r in R]).mean(0)
            best=[cfg[j] for j in np.argsort(-pd)[:3]]; best+=[max((c for c in cfg if c[0]==k),key=lambda c:pd[cfg.index(c)]) for k in dict.fromkeys(c[0] for c in cfg)]; best=list(dict.fromkeys(best))
            arms=best+[('hier-full',),('hier-point',),('random',),('oracle',),('fullsweep256',)]
            R=P.map(job,[('test',snr,T,i,arms) for i in range(ntest)],chunksize=4)
            np.savez_compressed(f'{OUT}/classical_{snr}_{T}.npz',u=np.array([[x[0] for x in r] for r in R]),v=np.array([[x[1] for x in r] for r in R]),arms=np.array([json.dumps(a) for a in arms]))
            json.dump(dict(val={json.dumps(c):float(p) for c,p in zip(cfg,pd)}),open(f'{OUT}/classical_val_{snr}_{T}.json','w'))
            print('[RESULT]',snr,T,f'{time.time()-t:.0f}s',{json.dumps(a):round(float(np.mean([r[j][2] for r in R])),3) for j,a in enumerate(arms)},flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='smoke': main('bank.npz',4,4,[(5,32),(0,64)],CFG[::7])
    else: main(sys.argv[1],200,1000,[(s,T) for s in(5,0,10,-5,15) for T in(32,64)],CFG)
    print('DONE')
