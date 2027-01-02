"""Classical arms (CPU). usage: classical.py pure | cb   (cb = same adaptive rules, started from the first beams each trained network learned)
Configs are tuned per SNR, pilot count and phase error (0 and 5 deg) on validation scenes, then tested on 2000 fresh scenes at every phase error. Up to 6 adaptive rounds, same as the network."""
import sys,json,time,os,glob
from dec import *
from multiprocessing import Pool
OUT=os.environ.get('IABR_OUT','results'); SMALL=os.environ.get('IABR_SMALL')=='1'; WORK=int(os.environ.get('IABR_WORKERS',0)) or max(1,(os.cpu_count() or 4)-2); B=BK=None; CB={}
PURE=[('pure',k,K,f,r) for k in('nomp','mf','sbl') for K in(3,4,6) for f in(.25,.5,.75) for r in(1,2,4,6)]
def init(cb): 
    global B; B=dict(np.load('bank3.npz')); CB.update(cb)
def job(a):
    split,snr,T,dl,i,arms=a; U,V,al,er,et=[B[f'{split}_{snr}_{q}'][i] for q in('u','v','a','er','et')]; er,et=er*np.deg2rad(dl),et*np.deg2rad(dl); s=np.sqrt(10**(-snr/10)/2); o=[]
    for c in arms:
        import zlib; g=np.random.default_rng([snr+50,T,dl,i,split=='test',zlib.crc32(json.dumps(c).encode())]); m=mk_meas_err(U,V,al,s,er,et,g)
        if c[0]=='random': W,F=rnd(T,g),rnd(T,g); e=nomp(m(W,F),W,F)
        elif c[0]=='oracle': W,F=rnd(T//2,g),rnd(T//2,g); a_,b_=point(U,V,T//2); W,F=np.vstack([W,a_]),np.vstack([F,b_]); e=nomp(m(W,F),W,F)
        elif c[0]=='fullsweep256': D=np.exp(-1j*np.outer(n,2*np.pi*np.arange(16)/16)).T/4; W,F=np.repeat(D,16,0),np.tile(D,(16,1)); e=nomp(m(W,F),W,F)
        else:
            src,kind,K,f,R=c; T1=int(round(T*f)); W,F=(rnd(T1,g),rnd(T1,g)) if src=='pure' else [z[:T1] for z in CB[src]]; y=m(W,F); left=T-T1
            for r in range(R):
                k=left//(R-r); left-=k
                if not k: continue
                uu,vv=nomp(y,W,F,K)[:2] if kind=='nomp' else (top(cmap(y,W,F),K,64,4) if kind=='mf' else top(sbl(y,W,F,2*s*s),K,32,2))
                a_,b_=point(uu,vv,k); W=np.vstack([W,a_]); F=np.vstack([F,b_]); y=np.append(y,m(a_,b_))
            assert len(y)==T; e=nomp(y,W,F)
        o.append((e[0],e[1]))
    return o
def run(P,split,snr,T,dl,N,arms):
    R=P.map(job,[(split,snr,T,dl,i,arms) for i in range(N)],chunksize=4); u,v=[np.array([[x[q] for x in r] for r in R]) for q in(0,1)]
    return u,v,np.array([hits(u[:,j],v[:,j],*[BK[f'{split}_{snr}_{q}'][:N] for q in('psi','phi')]).mean()/6 for j in range(len(arms))])
if __name__=='__main__':
    mode=sys.argv[1]; BK=dict(np.load('bank3.npz')); cb={}; os.makedirs(OUT,exist_ok=True); NV,NT=(4,6) if SMALL else (200,2000)
    if mode=='cb':
        for p in sorted(glob.glob(f'{OUT}/codebook_v2_s*.npz')): z=np.load(p); cb[os.path.basename(p)[9:-4]]=(z['W'],z['F'])
        assert cb,'train the networks first'; cfg=[(s,k,K,f,r) for s in cb for k in('nomp','sbl') for K in(3,4) for f in(.25,.5,.75) for r in(1,2,4,6)]; ref=[]
    else: cfg=PURE; ref=[('random',),('oracle',),('fullsweep256',)]
    if SMALL: cfg=cfg[::13]
    with Pool(WORK,init,(cb,)) as P:
        for snr in ((0,) if SMALL else (0,-5,5,10,15)):
            for T in TS:
                vp=f'{OUT}/classical_{mode}_val_{snr}_{T}.json'
                if not os.path.exists(vp):
                    t=time.time(); val={d:run(P,'val',snr,T,d,NV,cfg)[2].tolist() for d in(0,5)}; arms=[]
                    for d in val:
                        o=np.argsort(-np.array(val[d])); arms+=[cfg[j] for j in o[:2]]+[next(cfg[j] for j in o if cfg[j][1]==k) for k in dict.fromkeys(c[1] for c in cfg)]
                    arms=list(dict.fromkeys(arms))+ref; json.dump(dict(cfg=cfg,val=val,arms=arms),open(vp+'.tmp','w')); os.replace(vp+'.tmp',vp); print(f'[VAL] {mode} {snr} dB T={T} {time.time()-t:.0f}s',flush=True)
                arms=[tuple(a) for a in json.load(open(vp))['arms']]
                for d in DELTAS:
                    fp=f'{OUT}/classical_{mode}_{snr}_{T}_{d}.npz'
                    if os.path.exists(fp): continue
                    t=time.time(); u,v,pd=run(P,'test',snr,T,d,NT,arms); save_npz(fp,u=u,v=v,arms=np.array([json.dumps(a) for a in arms])); j=max((j for j,a in enumerate(arms) if len(a)>1),key=lambda j:pd[j])
                    print(f'[RESULT] classical-{mode} {snr} dB T={T} phase {d} deg: best {pd[j]:.3f} {arms[j]} {time.time()-t:.0f}s',flush=True)
    print('DONE')
