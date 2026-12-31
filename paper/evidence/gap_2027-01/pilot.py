"""Pilot: learned WHERE-TO-LOOK. Stage 1 = T/2 fixed random-phase beam pairs; MLP -> 32x32 posterior map; stage 2 = T/2 pointed beams; SAME NOMP decoder for all arms.
All arms share the stage-1 beams, scenes and stage-1 noise. Train on fresh synthetic scenes (seed 1), test seeds 870000+snr. One training seed."""
import sys, json, time
from headroom import *
import torch, torch.nn as nn
torch.set_num_threads(2); torch.manual_seed(1)
T=int(sys.argv[1]); MINS=float(sys.argv[2]); N=int(sys.argv[3]); T1=T//2; G=32
g0=np.random.default_rng(5); W1,F1=rnd(T1,g0),rnd(T1,g0); Wt,Ft=torch.tensor(W1,dtype=torch.complex64),torch.tensor(F1,dtype=torch.complex64); nt=torch.arange(16.)
def batch(B):
    a=torch.rand(4*B,3,2)*np.pi; d=(a[:,[0,0,1]]-a[:,[1,2,2]]).norm(dim=-1).min(1)[0]; a=a[d>=np.pi/6][:B]; B=len(a)   # same 30-deg rule, uniform angles
    u,v=np.pi*torch.cos(a[...,0]),np.pi*torch.cos(a[...,1]); x=torch.randn(B,3,2)@torch.tensor([1.,1j],dtype=torch.complex64).view(2,1).real*0 if False else torch.complex(torch.randn(B,3),torch.randn(B,3))/6**.5
    ar=torch.exp(-1j*u[...,None]*nt)/4; at=torch.exp(1j*v[...,None]*nt)/4
    y=(16*(ar@Wt.conj().T)*(at@Ft.T)*x[...,None]).sum(1); s=10**(-(torch.rand(B,1)*14-4)/20)/2**.5
    y=y+s*torch.complex(torch.randn(B,T1),torch.randn(B,T1)); c=lambda z:(torch.round((z+np.pi)/(2*np.pi)*G).long()%G)
    return feat(y,s),c(u)*G+c(v)
def feat(y,s): p=y.abs().square().mean(1,keepdim=True).sqrt(); return torch.cat([y.real/p,y.imag/p,torch.log(p),torch.log(s)],1).float()
class R(nn.Module):
    def __init__(s,w): super().__init__(); s.f=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Linear(w,w))
    def forward(s,x): return x+s.f(x)
net=nn.Sequential(nn.Linear(2*T1+2,768),R(768),R(768),R(768),nn.LayerNorm(768),nn.Linear(768,G*G)); opt=torch.optim.AdamW(net.parameters(),1e-3)
t0=time.time(); k=0; run=[]
while (el:=(time.time()-t0)/60)<MINS:
    for q in opt.param_groups: q['lr']=1e-3*(0.5+0.5*np.cos(np.pi*el/MINS))+1e-6
    X,c=batch(512); L=-torch.log_softmax(net(X),1).gather(1,c).mean(); opt.zero_grad(); L.backward(); opt.step(); run.append(L.item()); k+=1
    if k%1000==0: print(k,f'{el:.1f}min loss {np.mean(run[-500:]):.3f} (uniform {np.log(G*G):.3f})',flush=True)
torch.save(net.state_dict(),f'C:/Users/Milon/iabr_deep_research_cache/gap_pilot_T{T}.pt'); net.eval(); CG=-np.pi+2*np.pi*np.arange(G)/G
def peaks(p,K):                                                     # K cells by 3x3 mass, with suppression
    p=p.reshape(G,G); m=sum(np.roll(p,(i,j),(0,1)) for i in(-1,0,1) for j in(-1,0,1)); u,v,w=[],[],[]
    for _ in range(K):
        i,j=np.unravel_index(m.argmax(),m.shape); I=np.ix_((i+np.arange(-1,2))%G,(j+np.arange(-1,2))%G); q=p[I]/p[I].sum()
        u.append(CG[i]+(q.sum(1)@[-1,0,1])*2*np.pi/G); v.append(CG[j]+(q.sum(0)@[-1,0,1])*2*np.pi/G); w.append(m[i,j]); m[np.ix_((i+np.arange(-2,3))%G,(j+np.arange(-2,3))%G)]=0
    return np.array(u),np.array(v),np.array(w)
for snr in (0,5):
    rng=np.random.default_rng(870000+snr); psi,phi,al=S.sample_paths(np.full(N,3),rng); bank=dict(psi=psi,phi=phi,L=np.full(N,3)); U,V=np.pi*np.cos(psi),np.pi*np.cos(phi); s=np.sqrt(10**(-snr/10)/2); P={}
    for i in range(N):
        g=np.random.default_rng([snr,T,i,9]); meas=lambda W,F: resp(W,F,U[i],V[i])[0]@al[i]+s*(g.standard_normal(len(W))+1j*g.standard_normal(len(W)))
        put=lambda k,e: P.setdefault(k,[]).append(tuple(a.ravel() for a in C.uv_to_angles(np.angle(np.exp(1j*e[0]))[None],np.angle(np.exp(1j*e[1]))[None])))
        y1=meas(W1,F1); e1=nomp(y1,W1,F1); put('stage1 only (T/2)',e1)
        def go(us,vs,rounds=1):
            W,F,y=W1,F1,y1; left=T-T1
            for r in range(rounds):
                m=left//(rounds-r); left-=m
                if r: us,vs=nomp(y,W,F)[:2]
                a,b=point(us,vs,m,g); W=np.vstack([W,a]); F=np.vstack([F,b]); y=np.append(y,meas(a,b))
            return nomp(y,W,F)
        with torch.no_grad(): p=torch.softmax(net(feat(torch.tensor(y1)[None],torch.tensor([[s]]))),1)[0].double().numpy()
        pk={K:peaks(p.copy(),K) for K in (3,4,6)}
        put('classical 1 round',go(*e1[:2])); put('classical 4 rounds',go(*e1[:2],4))
        for K in (3,4,6): put(f'net top{K}',go(*pk[K][:2]))
        put('net top3 then 4 rounds',go(*pk[3][:2],4)); put('net top4 then 2 rounds',go(*pk[4][:2],2))
        put('ORACLE',go(U[i],V[i]))
    St={k:C.scene_stats(q,bank) for k,q in P.items()}; r={k:round(float(C.metric_from_stats(z,np.arange(N))['pd_paper']),3) for k,z in St.items()}
    bi=np.random.default_rng(0).integers(0,N,(2000,N)); pd=lambda z: z[bi,0].sum(1)/(z[bi,0]+z[bi,1]).sum(1); bc=max(('classical 1 round','classical 4 rounds'),key=lambda k:r[k])
    r['CI vs '+bc]={k:[round(float(q),3) for q in np.percentile(pd(St[k])-pd(St[bc]),[2.5,97.5])] for k in P if k.startswith('net')}
    json.dump(r,open(f'pilot_T{T}_{snr}dB.json','w'),indent=1); print('SNR',snr,'T',T,json.dumps(r),flush=True)
