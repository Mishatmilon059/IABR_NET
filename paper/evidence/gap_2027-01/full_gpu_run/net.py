"""Model, training (resumable) and evaluation. Learned adaptive probing. history of (beams, y) -> 64x64 posterior map of path locations -> next beams. NOMP decodes everything at the end.
Phase A: posterior net, beams = pointing at K posterior peaks (on-policy histories). Phase B: end-to-end, beams = pointing phase + learned residual phases, trained through the measurement."""
import sys, os, json, time, math, csv
from dec import *
import torch, torch.nn as nn, torch.nn.functional as TF
from torch.utils.checkpoint import checkpoint
C64=torch.complex64; dev='cuda' if torch.cuda.is_available() else 'cpu'; NN=torch.arange(16.,device=dev); CB=-math.pi+2*math.pi*torch.arange(32.,device=dev)/32
steer=lambda u: torch.polar(torch.full(u.shape+(16,),.25,device=u.device),-u[...,None]*NN)
ph=lambda e: torch.polar(torch.ones_like(e),e)[:,None]
def measure(W,F,u,v,x,s,er,et):                                      # W,F (B,m,16) u,v,x (B,L) s (B,1) er,et (B,16): phase error per antenna, fixed for a whole scene
    r=torch.einsum('bmn,bln->bml',W.conj(),steer(u)*ph(er)); t=torch.einsum('bmn,bln->bml',F,(steer(v)*ph(et)).conj())
    y=16*(r*t*x[:,None]).sum(-1); return y+s*torch.complex(torch.randn(y.shape,device=dev),torch.randn(y.shape,device=dev))
def scenes(B):
    a=torch.rand(5*B,3,2,device=dev)*math.pi; d=(a[:,[0,0,1]]-a[:,[1,2,2]]).norm(dim=-1).min(1)[0]; a=a[d>=math.pi/6][:B]; assert len(a)==B
    x=torch.complex(torch.randn(B,3,device=dev),torch.randn(B,3,device=dev))/6**.5; snr=torch.where(torch.rand(B,1,device=dev)<.6,torch.rand(B,1,device=dev)*13-7,torch.rand(B,1,device=dev)*23-7); s=10**(-snr/20)/2**.5   # 60% of scenes at -7..6 dB, rest -7..16
    d=torch.rand(B,1,device=dev)*math.radians(5); e=lambda:(torch.rand(B,16,device=dev)*2-1)*d                     # max phase error drawn per scene from 0..5 deg
    return math.pi*torch.cos(a[...,0]),math.pi*torch.cos(a[...,1]),x,s,e(),e()
def label(u,v): c=lambda z:(torch.round((z+math.pi)/(2*math.pi)*64).long()%64); return c(u)*64+c(v)
class Blk(nn.Module):
    def __init__(s,d,cross=True):
        super().__init__(); s.c=cross; s.n1,s.n2,s.n3=nn.LayerNorm(d),nn.LayerNorm(d),nn.LayerNorm(d); s.q=nn.Linear(d,3*d); s.o=nn.Linear(d,d); s.ff=nn.Sequential(nn.Linear(d,3*d),nn.GELU(),nn.Linear(3*d,d))
        if cross: s.xq,s.xk,s.xo=nn.Linear(d,d),nn.Linear(d,2*d),nn.Linear(d,d)
    def att(s,q,k,v): h=lambda z:z.view(z.shape[0],z.shape[1],8,-1).transpose(1,2); return TF.scaled_dot_product_attention(h(q),h(k),h(v)).transpose(1,2).flatten(2)
    def forward(s,x,m=None):
        q,k,v=s.q(s.n1(x)).chunk(3,-1); x=x+s.o(s.att(q,k,v))
        if s.c: k,v=s.xk(m).chunk(2,-1); x=x+s.xo(s.att(s.xq(s.n2(x)),k,v))
        return x+s.ff(s.n3(x))
class Net(nn.Module):
    def __init__(s,d=192,ne=3,nd=5):
        super().__init__(); s.cw,s.cf=nn.Parameter(torch.rand(48,16)*2*math.pi),nn.Parameter(torch.rand(48,16)*2*math.pi)     # learned first-round codebook (nested)
        s.tok=nn.Linear(69,d); s.enc=nn.ModuleList([Blk(d,False) for _ in range(ne)]); s.pat=nn.Linear(24,d); s.pos=nn.Parameter(torch.randn(256,d)*.02)
        s.dec=nn.ModuleList([Blk(d) for _ in range(nd)]); s.nl=nn.LayerNorm(d); s.out=nn.Linear(d,16)
        s.bq=nn.Linear(36,d); s.bd=nn.ModuleList([Blk(d) for _ in range(2)]); s.bn=nn.LayerNorm(d); s.bo=nn.Linear(d,32); nn.init.zeros_(s.bo.weight); nn.init.zeros_(s.bo.bias)
    def first(s,B,T0): p=lambda c:torch.polar(torch.full((T0,16),.25,device=dev),c[:T0]).expand(B,-1,-1); return p(s.cw),p(s.cf)
    def feats(s,W,F,y,sg,known):
        rm=y.abs().square().mean(1,keepdim=True).sqrt(); z=y/rm; A=steer(CB); P=W.conj()@A.T; Q=F@A.conj().T
        c=torch.einsum('bmi,bmj,bm->bij',P.conj(),Q.conj(),z); nr=torch.einsum('bmi,bmj->bij',P.abs()**2,Q.abs()**2)+1e-3; c=c/nr.sqrt()
        g=torch.stack([c.real,c.imag,c.abs()**2/3,nr.log(),(c.abs()**2+1e-3).log(),nr/ nr.mean((1,2),keepdim=True)],1); g=TF.pixel_unshuffle(g,2).flatten(2).transpose(1,2)
        ls_=torch.where(known,(sg/rm).log(),torch.zeros_like(rm)); e=lambda q:q.expand(-1,y.shape[1])[...,None]
        return torch.cat([z.real[...,None],z.imag[...,None],W.real*4,W.imag*4,F.real*4,F.imag*4,e(ls_),e(known.float()),torch.full_like(z.real,y.shape[1]/32)[...,None]],-1),g
    def forward(s,W,F,y,sg,known):
        t,g=s.feats(W,F,y,sg,known)
        with torch.autocast('cuda',torch.float16,enabled=dev=='cuda'):
            m=s.tok(t)
            for b in s.enc: m=b(m)
            x=s.pat(g)+s.pos
            for b in s.dec: x=b(x,m)
            L=s.out(s.nl(x)).float()
        return L.view(-1,16,16,4,4).transpose(2,3).reshape(-1,4096),(m,x)
    def beams(s,h,pu,pv,m,e2e):                                      # pu,pv (B,K) peak positions
        K=pu.shape[1]; k=torch.arange(m,device=dev)%K; o=torch.tensor([[-1.,-1],[1,1],[-1,1],[1,-1]],device=dev)[(torch.arange(m,device=dev)//K)%4]*math.pi/16
        u,v=pu[:,k]+o[:,0],pv[:,k]+o[:,1]; a,b=-u[...,None]*NN,-v[...,None]*NN
        if e2e:
            f=lambda z:torch.stack([torch.sin(z),torch.cos(z),torch.sin(2*z),torch.cos(2*z)],-1); q=torch.cat([f(u),f(v),TF.one_hot(k%8,8).float().expand(len(u),-1,-1),TF.one_hot(torch.arange(m,device=dev)%16,16).float().expand(len(u),-1,-1),f(torch.full_like(u,m/16.))],-1)
            with torch.autocast('cuda',torch.float16,enabled=dev=='cuda'):
                q=s.bq(q); mem=torch.cat(h,1)
                for bl in s.bd: q=bl(q,mem)
                d=s.bo(s.bn(q)).float()
            a,b=a+d[...,:16],b+d[...,16:]
        return torch.polar(torch.full_like(a,.25),a),torch.polar(torch.full_like(b,.25),b)
@torch.no_grad()
def peaks(L,K):
    p=torch.softmax(L,1).view(-1,1,64,64); k=torch.ones(1,1,5,5,device=dev); m=TF.conv2d(TF.pad(p,(2,)*4,'circular'),k)[:,0]; B=len(m); ix=torch.arange(64,device=dev); U,V=[],[]
    for _ in range(K):
        q=m.flatten(1).argmax(1); i,j=q//64,q%64; di=(ix[None]-i[:,None]+32)%64-32; dj=(ix[None]-j[:,None]+32)%64-32
        w=p[:,0]*(di.abs()<=2)[:,:,None]*(dj.abs()<=2)[:,None]; w=w/w.sum((1,2),keepdim=True).clamp_min(1e-12); h=2*math.pi/64
        U.append(-math.pi+h*(i+(w*di[:,:,None]).sum((1,2)))); V.append(-math.pi+h*(j+(w*dj[:,None]).sum((1,2))))
        m=m.masked_fill((di.abs()<=4)[:,:,None]&(dj.abs()<=4)[:,None],-1)
    return torch.stack(U,1),torch.stack(V,1)
def rollout(net,sc,T0,ms,K,e2e,known,lab=None):
    ck=(lambda f,*a:checkpoint(f,*a,use_reentrant=False)) if lab is not None else (lambda f,*a:f(*a)); u,s=sc[0],sc[3]; W,F=net.first(len(u),T0); y=measure(W,F,*sc); Ls=[]
    for j,m in enumerate(list(ms)+[0]):
        L,h=ck(net,W,F,y,s,known)
        if lab is not None: Ls.append(-torch.log_softmax(L,1).gather(1,lab).mean())
        if m==0: return W,F,y,L,Ls
        a,b=ck(net.beams,h,*peaks(L,K),m,e2e); W,F,y=torch.cat([W,a],1),torch.cat([F,b],1),torch.cat([y,measure(a,b,*sc)],1)
        if lab is None and j==len(ms)-1: return W,F,y,L,Ls              # inference: no map needed after the last beams
CF={32:[(8,(8,8,8)),(16,(8,8)),(16,(16,)),(24,(8,))],64:[(16,(16,16,16)),(16,(8,)*6),(24,(8,)*5),(32,(16,16)),(32,(8,)*4),(48,(16,))]}
class NA(Net):                                                       # control: all T beams learned in advance, nothing adapts; a separate codebook for each T
    def __init__(s,*a): super().__init__(*a); s.cw,s.cf=nn.Parameter(torch.rand(96,16)*2*math.pi),nn.Parameter(torch.rand(96,16)*2*math.pi)
    def first(s,B,T0): o={32:0,64:32}[T0]; p=lambda c:torch.polar(torch.full((T0,16),.25,device=dev),c[o:o+T0]).expand(B,-1,-1); return p(s.cw),p(s.cf)
def plan(r):                                                         # random pilot budget and schedule; 8-beam rounds are included because evaluation uses them
    T=int(r.choice([32,64])); T0=int(r.choice([8,16,24] if T==32 else [16,24,32,48])); m=int(r.choice([8,16] if T==32 else [8,16,24])); ms=[m]*((T-T0)//m) or [T-T0]; ms[-1]+=T-T0-sum(ms); return T,T0,ms,int(r.choice([3,4,6,8]))
def train(net,ema,steps,mode,bs,lr,tag,out,seed,log_every=500):
    """mode A: map only, B: end to end, NA: fixed beams. Full state (weights, optimiser, random state) saved every log_every steps; restarting continues from there."""
    e2e=mode=='B'; ps=[p for n_,p in net.named_parameters() if e2e or not n_.startswith('b')]; opt=torch.optim.AdamW(ps,lr,weight_decay=0. if mode=='NA' else 1e-4,betas=(.9,.98)); sca=torch.amp.GradScaler('cuda',enabled=dev=='cuda'); r=np.random.default_rng([seed,len(mode)+e2e]); k=0; log=[]; t0=time.time(); ck=f'{out}/state_{tag}.pt'
    if os.path.exists(ck):
        z=torch.load(ck,map_location=dev,weights_only=False); net.load_state_dict(z['net']); ema.load_state_dict(z['ema']); opt.load_state_dict(z['opt']); sca.load_state_dict(z['sca']); r.bit_generator.state=z['np']; torch.set_rng_state(z['rng'].cpu()); k=z['k']
        if dev=='cuda' and z['cuda'] is not None: torch.cuda.set_rng_state(z['cuda'].cpu())
        print(f'{tag} resumed at step {k}',flush=True)
    k0=k
    while k<steps:
        for q in opt.param_groups: q['lr']=lr*min(1,(k+1)/500)*(.02+.98*.5*(1+math.cos(math.pi*k/steps)))
        T,T0,ms,K=plan(r); sc=scenes(bs); kn=torch.rand(bs,1,device=dev)<.5
        if mode=='NA': T0,ms=T,[]
        Ls=rollout(net,sc,T0,ms,K,e2e,kn,label(*sc[:2]))[4]; L=(Ls[-1]+.3*sum(Ls[:-1])/max(len(Ls)-1,1)) if e2e else sum(Ls)/len(Ls)
        opt.zero_grad(); sca.scale(L).backward(); sca.unscale_(opt); gn=nn.utils.clip_grad_norm_(ps,1.); sca.step(opt); sca.update(); k+=1; log.append(Ls[-1].detach())
        with torch.no_grad(): torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-min(.999,(k+1)/(k+10)))
        if k%log_every==0 or k==steps:
            nll=float(torch.stack(log).mean()); log=[]; rate=(k-k0)/(time.time()-t0)*60; assert math.isfinite(nll),'training diverged'
            print(f'{tag} step {k}/{steps} NLL {nll:.3f} {rate:.0f} steps/min, {(steps-k)/rate/60:.1f} h left',flush=True)
            with open(f'{out}/train_{tag}.csv','a',newline='') as f: csv.writer(f).writerow([k,round(nll,4),round(float(gn),3),round(rate,1)])
            torch.save(dict(net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),sca=sca.state_dict(),np=r.bit_generator.state,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if dev=='cuda' else None,k=k),ck+'.tmp'); os.replace(ck+'.tmp',ck)
    net.load_state_dict(ema.state_dict())
@torch.no_grad()
def evaluate(net,bank,split,snr,dl,cfg,N,pool,known,seed):
    T0,ms,K,last=cfg; t=lambda q,d=torch.float32:torch.tensor(bank[f'{split}_{snr}_{q}'][:N],device=dev,dtype=d); torch.manual_seed(100000*seed+1000*(snr+50)+dl)
    u=t('u'); s=torch.full((len(u),1),10**(-snr/20)/2**.5,device=dev); sc=(u,t('v'),t('a',C64),s,t('er')*math.radians(dl),t('et')*math.radians(dl)); R=[]
    for i in range(0,len(u),250): R.append(rollout(net,tuple(z[i:i+250] for z in sc),T0,ms[:-1] if last else ms,K,True,torch.full((len(u[i:i+250]),1),known,device=dev))[:3])
    W,F,y=[torch.cat(z) for z in zip(*R)]; c=lambda z:z.cpu().numpy().astype(complex); dec=lambda:[np.array(q) for q in zip(*pool.map(fin,list(zip(c(y),c(W),c(F))),chunksize=8))]
    if last:                                                         # last round aimed by the NOMP estimate instead of the network
        pu,pv=[torch.tensor(q,device=dev,dtype=torch.float32) for q in dec()]; a,b=net.beams(None,pu,pv,ms[-1],False); y=torch.cat([y,measure(a,b,*sc)],1); W,F=torch.cat([W,a],1),torch.cat([F,b],1)
    U,V=dec(); return U,V,hits(U,V,bank[f'{split}_{snr}_psi'][:N],bank[f'{split}_{snr}_phi'][:N]).mean()/6,W.shape[1]
