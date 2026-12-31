"""Headroom of (a) decoder search and (b) beam selection at a fixed pilot budget T. Ideal hardware, L=3 known, 16x16.
y_t = w_t^H H f_t + n_t, unit-norm beams, E|n|^2 = 10^(-SNR/10) (same SNR definition as the benchmark; T=256 DFT = the full sweep).
Decoder everywhere: greedy 4x grid + joint Gauss-Newton on all paths (NOMP type, arbitrary beams). Fresh scenes, common per cell."""
import os, sys, json, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
os.environ.setdefault('IABR2_SUITE','D:/ai_ml_project')
sys.path[:0]=['D:/ai_ml_project/paper/evidence/new_results','D:/ai_ml_project/IABR_v2_extracted/IABR_v2']
import numpy as np, common as C, iabr2_sim as S
n=np.arange(16); GRID=-np.pi+2*np.pi*np.arange(64)/64; AG=np.exp(-1j*np.outer(n,GRID))/4
st=lambda u: np.exp(-1j*np.outer(n,np.atleast_1d(u)))/4            # (16,K)
def resp(W,F,u,v):                                                  # W,F (T,16) rows = beams
    a=st(u); b=st(v); r=W.conj()@a; t=F@b.conj()
    return 16*r*t, 16*(W.conj()@(-1j*n[:,None]*a))*t, 16*r*(F@(1j*n[:,None]*b.conj()))
def ls(G,y): return np.linalg.lstsq(G,y,rcond=None)[0]
def refine(y,W,F,u,v,it):
    u,v=u.copy(),v.copy(); G,Du,Dv=resp(W,F,u,v); x=ls(G,y); r=y-G@x; c=np.vdot(r,r).real; lam=1e-3
    for _ in range(it):
        J=np.concatenate([G,1j*G,Du*x,Dv*x],1); J=np.concatenate([J.real,J.imag]); rr=np.concatenate([r.real,r.imag])
        A=J.T@J; g=J.T@rr; ok=False
        for _ in range(4):
            d=np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-9),g); K=len(u)
            u2=u+np.clip(d[2*K:3*K],-.2,.2); v2=v+np.clip(d[3*K:],-.2,.2)
            G2,a,b=resp(W,F,u2,v2); x2=ls(G2,y); r2=y-G2@x2; c2=np.vdot(r2,r2).real
            if c2<c: ok=True; break
            lam*=10
        if not ok: break
        done=(c-c2)<1e-7*c; u,v,G,Du,Dv,x,r,c=u2,v2,G2,a,b,x2,r2,c2; lam=max(lam/10,1e-6)
        if done: break
    return u,v,x,c
def cmap(r,W,F):
    P=W.conj()@AG; Q=F@AG.conj()
    return np.abs((P.conj()*r[:,None]).T@Q.conj())**2/((np.abs(P)**2).T@(np.abs(Q)**2)+1e-6)
def nomp(y,W,F,L=3,first=0,u=None,v=None):
    u=np.zeros(0) if u is None else u; v=np.zeros(0) if v is None else v; r=y
    if len(u): G=resp(W,F,u,v)[0]; r=y-G@ls(G,y)
    while len(u)<L:
        m=cmap(r,W,F)
        for _ in range(first if len(u)==0 else 0):                  # skip the strongest peaks for a restart
            i,j=np.unravel_index(m.argmax(),m.shape); m[np.ix_((i+np.arange(-4,5))%64,(j+np.arange(-4,5))%64)]=0
        i,j=np.unravel_index(m.argmax(),m.shape)
        u,v,x,c=refine(y,W,F,np.append(u,GRID[i]),np.append(v,GRID[j]),4); G=resp(W,F,u,v)[0]; r=y-G@x
    return refine(y,W,F,u,v,15)
def multistart(y,W,F):
    best=min((nomp(y,W,F,first=k) for k in range(5)),key=lambda s:s[3])
    for _ in range(2):                                              # drop-one / re-add swaps
        for k in range(3):
            z=nomp(y,W,F,u=np.delete(best[0],k),v=np.delete(best[1],k))
            if z[3]<best[3]: best=z
    return best
def rnd(T,g): return np.exp(1j*g.uniform(0,2*np.pi,(T,16)))/4
def point(us,vs,T,g):                                               # T beams cycling over paths, dithered +-1/4 beamwidth
    k=np.arange(T)%len(us); q=np.pi/8/2
    o=np.array([[-1,-1],[1,1],[-1,1],[1,-1]])[(np.arange(T)//len(us))%4]*q
    return st(us[k]+o[:,0]).T, st(vs[k]+o[:,1]).T
def adaptive(meas,T,g,rounds,truth=None):
    T1=T//2; W,F=rnd(T1,g),rnd(T1,g); y=meas(W,F); e=nomp(y,W,F); left=T-T1
    for k in range(rounds):
        m=left//(rounds-k); left-=m; uu,vv=truth if truth else e[:2]; a,b=point(uu,vv,m,g)
        W=np.vstack([W,a]); F=np.vstack([F,b]); y=np.append(y,meas(a,b)); e=nomp(y,W,F)
    return e
def main(N=300,snrs=(0,5,10,15)):
    Wd=np.repeat(S.W_IDEAL.T,16,0); Fd=np.tile(S.F_IDEAL.T,(16,1)); out={}
    for snr in snrs:
        rng=np.random.default_rng(990000+snr); psi,phi,al=S.sample_paths(np.full(N,3),rng); bank=dict(psi=psi,phi=phi,L=np.full(N,3))
        U,V=np.pi*np.cos(psi),np.pi*np.cos(phi); s=np.sqrt(10**(-snr/10)/2)
        for T in (32,64,128,256):
            t0=time.time(); P={}; loss=wrong=0
            for i in range(N):
                g=np.random.default_rng([snr,T,i])
                meas=lambda W,F: resp(W,F,U[i],V[i])[0]@al[i]+s*(g.standard_normal(len(W))+1j*g.standard_normal(len(W)))
                put=lambda k,e: P.setdefault(k,[]).append(tuple(a.ravel() for a in C.uv_to_angles(np.angle(np.exp(1j*e[0]))[None],np.angle(np.exp(1j*e[1]))[None])))
                ix=g.permutation(256)[:T]; y=meas(Wd[ix],Fd[ix]); put('DFT subset NOMP',nomp(y,Wd[ix],Fd[ix]))
                W,F=rnd(T,g),rnd(T,g); y=meas(W,F); a=nomp(y,W,F); put('random NOMP',a)
                b=multistart(y,W,F); put('random multistart',b); o=refine(y,W,F,U[i],V[i],15); put('random truth-seeded',o)
                loss+=o[3]<b[3]*(1-1e-6)
                put('adaptive 1 round',adaptive(meas,T,g,1)); put('adaptive 4 rounds',adaptive(meas,T,g,4))
                put('ORACLE pointing',adaptive(meas,T,g,1,(U[i],V[i])))
            St={k:C.scene_stats(p,bank) for k,p in P.items()}; r={k:float(C.metric_from_stats(z,np.arange(N))['pd_paper']) for k,z in St.items()}
            bi=np.random.default_rng(0).integers(0,N,(2000,N)); pd=lambda z: z[bi,0].sum(1)/(z[bi,0]+z[bi,1]).sum(1)
            ci=lambda a,b: [round(float(q),3) for q in np.percentile(pd(St[a])-pd(St[b]),[2.5,97.5])]
            r['search_loss_frac']=loss/N; r['ci oracle-adaptive4']=ci('ORACLE pointing','adaptive 4 rounds'); r['ci adaptive4-multistart']=ci('adaptive 4 rounds','random multistart')
            out[f'{snr}dB T{T}']=r; json.dump(out,open('headroom_'+'_'.join(map(str,snrs))+'.json','w'),indent=1)
            print(f'SNR {snr} T {T} ({time.time()-t0:.0f}s)',{k:(round(x,3) if isinstance(x,float) else x) for k,x in r.items()},flush=True)
if __name__=='__main__': main(int(sys.argv[1]),tuple(map(int,sys.argv[2].split(','))))
