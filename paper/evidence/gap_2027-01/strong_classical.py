"""Strong classical adaptive controls: can a non-learned policy close the oracle gap? True noise level given to the bootstrap policy."""
import sys, json, time
from headroom import *
def policy(meas,T,g,frac,rounds,s,boot=0,extra=0):
    T1=int(T*frac); W,F=rnd(T1,g),rnd(T1,g); y=meas(W,F); left=T-T1
    for k in range(rounds):
        m=left//(rounds-k); left-=m
        if boot:                                                    # bootstrap-Thompson: aim at refits of noise-perturbed data
            H=[nomp(y+s*(g.standard_normal(len(y))+1j*g.standard_normal(len(y))),W,F) for _ in range(boot)]
            uu=np.concatenate([h[0] for h in H]); vv=np.concatenate([h[1] for h in H])
        else: uu,vv=nomp(y,W,F,L=3+extra)[:2]                       # extra>0: hedge over L+extra candidates
        p=g.permutation(len(uu)); a,b=point(uu[p],vv[p],m,g)
        W=np.vstack([W,a]); F=np.vstack([F,b]); y=np.append(y,meas(a,b))
    return nomp(y,W,F)
ARMS={'point half r4':(.5,4,0,0),'hedge L+2 half r4':(.5,4,0,2),'hedge L+3 quarter r6':(.25,6,0,3),'boot3 half r4':(.5,4,3,0),'boot3 quarter r6':(.25,6,3,0),'boot3 70% r3':(.7,3,3,0)}
def main(snr,Ts,N):
    rng=np.random.default_rng(880000+snr); psi,phi,al=S.sample_paths(np.full(N,3),rng); bank=dict(psi=psi,phi=phi,L=np.full(N,3)); U,V=np.pi*np.cos(psi),np.pi*np.cos(phi); s=np.sqrt(10**(-snr/10)/2)
    for T in Ts:
        P={}; t0=time.time()
        for i in range(N):
            g=np.random.default_rng([snr,T,i,7])
            meas=lambda W,F: resp(W,F,U[i],V[i])[0]@al[i]+s*(g.standard_normal(len(W))+1j*g.standard_normal(len(W)))
            put=lambda k,e: P.setdefault(k,[]).append(tuple(a.ravel() for a in C.uv_to_angles(np.angle(np.exp(1j*e[0]))[None],np.angle(np.exp(1j*e[1]))[None])))
            for k,(f,r,b,x) in ARMS.items(): put(k,policy(meas,T,g,f,r,s,b,x))
            put('ORACLE',adaptive(meas,T,g,1,(U[i],V[i])))
        St={k:C.scene_stats(p,bank) for k,p in P.items()}; r={k:round(float(C.metric_from_stats(z,np.arange(N))['pd_paper']),3) for k,z in St.items()}
        best=max(ARMS,key=lambda k:r[k]); bi=np.random.default_rng(0).integers(0,N,(2000,N)); pd=lambda z: z[bi,0].sum(1)/(z[bi,0]+z[bi,1]).sum(1)
        r['best']=best; r['ci ORACLE-best']=[round(float(q),3) for q in np.percentile(pd(St['ORACLE'])-pd(St[best]),[2.5,97.5])]
        json.dump(r,open(f'strong_{snr}_{T}.json','w'),indent=1); print(snr,T,f'{time.time()-t0:.0f}s',r,flush=True)
main(int(sys.argv[1]),tuple(map(int,sys.argv[2].split(','))),int(sys.argv[3]))
