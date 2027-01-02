"""Shared numpy part: measurement model, the ONE decoder used by every arm (greedy grid + joint Gauss-Newton, NOMP type), classical probing policies."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import numpy as np, itertools
n=np.arange(16); GRID=-np.pi+2*np.pi*np.arange(64)/64; AG=np.exp(-1j*np.outer(n,GRID))/4
st=lambda u: np.exp(-1j*np.outer(n,np.atleast_1d(u)))/4
wrap=lambda x: np.angle(np.exp(1j*x))
def resp(W,F,u,v):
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
def nomp(y,W,F,L=3):
    u=v=np.zeros(0); r=y
    while len(u)<L:
        m=cmap(r,W,F); i,j=np.unravel_index(m.argmax(),m.shape)
        u,v,x,c=refine(y,W,F,np.append(u,GRID[i]),np.append(v,GRID[j]),4); r=y-resp(W,F,u,v)[0]@x
    return refine(y,W,F,u,v,15)
def rnd(T,g): return np.exp(1j*g.uniform(0,2*np.pi,(T,16)))/4
def point(us,vs,T):
    k=np.arange(T)%len(us); o=np.array([[-1,-1],[1,1],[-1,1],[1,-1]])[(np.arange(T)//len(us))%4]*np.pi/16
    return st(us[k]+o[:,0]).T, st(vs[k]+o[:,1]).T
def top(m,K,G,h):                                                    # K peaks of a G x G periodic map, +-h cells suppressed
    m=m.copy(); u,v=[],[]
    for _ in range(K):
        i,j=np.unravel_index(m.argmax(),m.shape); u.append(-np.pi+2*np.pi*i/G); v.append(-np.pi+2*np.pi*j/G)
        m[np.ix_((i+np.arange(-h,h+1))%G,(j+np.arange(-h,h+1))%G)]=-1
    return np.array(u),np.array(v)
G32=-np.pi+2*np.pi*np.arange(32)/32; A32=np.exp(-1j*np.outer(n,G32))/4
def sbl(y,W,F,s2,it=25):                                             # sparse Bayesian learning map, TRUE noise variance given
    A=16*((W.conj()@A32)[:,:,None]*(F@A32.conj())[:,None,:]).reshape(len(y),-1); AH=A.conj().T; g=np.full(1024,max((np.vdot(y,y).real/len(y)-s2),s2)/1024/ (np.abs(A)**2).mean())
    for _ in range(it):
        S=(A*g)@AH+s2*np.eye(len(y)); Q=np.linalg.solve(S,np.column_stack([y,A])); mu=g*(AH@Q[:,0]); g=np.abs(mu)**2+np.maximum(g-g**2*np.einsum('ij,ji->i',AH,Q[:,1:]).real,0)
    m=g.reshape(32,32); return sum(np.roll(m,(i,j),(0,1)) for i in(-1,0,1) for j in(-1,0,1))
def classical(meas,T,g,kind,K,frac,rounds,s2):
    T1=int(round(T*frac)); W,F=rnd(T1,g),rnd(T1,g); y=meas(W,F); left=T-T1
    for r in range(rounds):
        m=left//(rounds-r); left-=m
        if kind=='nomp': uu,vv=nomp(y,W,F,K)[:2]
        elif kind=='mf': uu,vv=top(cmap(y,W,F),K,64,4)
        else: uu,vv=top(sbl(y,W,F,s2),K,32,2)
        a,b=point(uu,vv,m); W=np.vstack([W,a]); F=np.vstack([F,b]); y=np.append(y,meas(a,b))
    return nomp(y,W,F)
_f=-np.pi+2*np.pi*np.arange(256)/256; _Af=np.exp(-1j*np.outer(n,_f))/4
def sector(S,k):                                                     # LS-designed unit-norm beam covering sector k of S (free amplitudes: generous to the baseline)
    g=((_f+np.pi)*S/(2*np.pi)).astype(int)==k; w=np.linalg.lstsq(_Af.conj().T,g*np.exp(-1j*7.5*_f),rcond=None)[0]; return w/np.linalg.norm(w)
SEC={S:np.array([sector(S,k) for k in range(S)]) for S in (4,8,16)}
def hier(meas,T,variant):                                            # simultaneous multi-path hierarchical search, adapted from Alkhateeb 2014 / Sun & Rappaport 2017
    P=np.array(list(itertools.product(range(4),range(4)))); W,F=SEC[4][P[:,0]],SEC[4][P[:,1]]; y=meas(W,F); last=np.abs(y); left=T-16
    plan=[(8,3),(16,3)] if T>=48 else ([(8,2),(16,2)] if variant=='full' else [(8,2)])
    for S,k in plan:
        P=np.array([(2*a+i,2*b+j) for a,b in P[np.argsort(-last)[:k]] for i in(0,1) for j in(0,1)]); a,b=SEC[S][P[:,0]],SEC[S][P[:,1]]
        z=meas(a,b); last=np.abs(z); W=np.vstack([W,a]); F=np.vstack([F,b]); y=np.append(y,z); left-=len(z)
    if left:
        a,b=point(*nomp(y,W,F)[:2],left); W=np.vstack([W,a]); F=np.vstack([F,b]); y=np.append(y,meas(a,b))
    return nomp(y,W,F)
def mk_meas(U,V,al,s,g): return lambda W,F: resp(W,F,U,V)[0]@al+s*(g.standard_normal(len(W))+1j*g.standard_normal(len(W)))
def quick_pd(e,U,V):                                                 # config selection only; reported numbers use the authors' own scorer
    P,Q=np.degrees(np.arccos(np.clip(wrap(e[0])/np.pi,-1,1))),np.degrees(np.arccos(np.clip(wrap(e[1])/np.pi,-1,1))); p,q=np.degrees(np.arccos(U/np.pi)),np.degrees(np.arccos(V/np.pi))
    k=min(itertools.permutations(range(3)),key=lambda k:sum(min(abs(P[i]-p[j])+abs(Q[i]-q[j]),1e3) for j,i in enumerate(k))); k=list(k)
    return ((np.abs(P[k]-p)<=1).sum()+(np.abs(Q[k]-q)<=1).sum())/6
# ---- added for the full run -------------------------------------------------------------------------------------------------
SNRS=(-5,0,5,10,15); TS=(32,64); DELTAS=(0,1,2,5)                     # dB, pilots, max phase error in degrees
def true_resp(W,F,u,v,er,et):                                         # array responses perturbed per antenna at BOTH ends (Meneses-Albala 2026, Sec. 2.2)
    return 16*(W.conj()@(st(u)*np.exp(1j*er)[:,None]))*(F@(st(v)*np.exp(1j*et)[:,None]).conj())
def mk_meas_err(U,V,al,s,er,et,g): return lambda W,F: true_resp(W,F,U,V,er,et)@al+s*(g.standard_normal(len(W))+1j*g.standard_normal(len(W)))
def fin(a): return nomp(*a)[:2]                                      # the decoder never sees the phase error
_PERM=np.array(list(itertools.permutations(range(3))))
def hits(u,v,psi,phi):                                                # authors' scorer, vectorised: Euclidean pairing, angle error <= 1 deg. returns hits out of 6 per scene
    a=lambda z:np.arccos(np.clip(wrap(z)/np.pi,-1,1)); p,q=a(np.asarray(u)),a(np.asarray(v)); i=np.arange(3)
    c=np.stack([np.hypot(p[:,k]-psi,q[:,k]-phi).sum(1) for k in _PERM],1).argmin(1); k=_PERM[c]; r=np.arange(len(p))[:,None]
    d=lambda x,y:np.abs(np.degrees(wrap(x-y)))<=1.0
    return d(p[r,k],psi).sum(1)+d(q[r,k],phi).sum(1)
def save_npz(path,**k):                                               # atomic, so an interrupted run never leaves a half file
    t=path+'.tmp.npz'; np.savez_compressed(t,**k); os.replace(t,path)
