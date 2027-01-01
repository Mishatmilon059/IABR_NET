"""Learned adaptive probing. history of (beams, y) -> 64x64 posterior map of path locations -> next beams. NOMP decodes everything at the end.
Phase A: posterior net, beams = pointing at K posterior peaks (on-policy histories). Phase B: end-to-end, beams = pointing phase + learned residual phases, trained through the measurement."""
import sys, os, json, time, math
from dec import *
from multiprocessing import Pool
import torch, torch.nn as nn, torch.nn.functional as TF
from torch.utils.checkpoint import checkpoint
C64=torch.complex64; dev='cuda' if torch.cuda.is_available() else 'cpu'; NN=torch.arange(16.,device=dev); CB=-math.pi+2*math.pi*torch.arange(32.,device=dev)/32
steer=lambda u: torch.polar(torch.full(u.shape+(16,),.25,device=u.device),-u[...,None]*NN)
def measure(W,F,u,v,x,s):                                            # W,F (B,m,16) u,v,x (B,L) s (B,1)
    r=torch.einsum('bmn,bln->bml',W.conj(),steer(u)); t=torch.einsum('bmn,bln->bml',F,steer(v).conj())
    y=16*(r*t*x[:,None]).sum(-1); return y+s*torch.complex(torch.randn(y.shape,device=dev),torch.randn(y.shape,device=dev))
def scenes(B):
    a=torch.rand(5*B,3,2,device=dev)*math.pi; d=(a[:,[0,0,1]]-a[:,[1,2,2]]).norm(dim=-1).min(1)[0]; a=a[d>=math.pi/6][:B]; assert len(a)==B
    x=torch.complex(torch.randn(B,3,device=dev),torch.randn(B,3,device=dev))/6**.5; s=10**(-(torch.rand(B,1,device=dev)*23-7)/20)/2**.5
    return math.pi*torch.cos(a[...,0]),math.pi*torch.cos(a[...,1]),x,s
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
    ck=(lambda f,*a:checkpoint(f,*a,use_reentrant=False)) if lab is not None else (lambda f,*a:f(*a)); u,v,x,s=sc; W,F=net.first(len(u),T0); y=measure(W,F,u,v,x,s); Ls=[]
    for j,m in enumerate(list(ms)+[0]):
        L,h=ck(net,W,F,y,s,known)
        if lab is not None: Ls.append(-torch.log_softmax(L,1).gather(1,lab).mean())
        if m==0: return W,F,y,L,Ls
        a,b=ck(net.beams,h,*peaks(L,K),m,e2e); W,F,y=torch.cat([W,a],1),torch.cat([F,b],1),torch.cat([y,measure(a,b,u,v,x,s)],1)
        if lab is None and j==len(ms)-1: return W,F,y,L,Ls              # inference: no map needed after the last beams
def _fin(a): e=nomp(*a[:3]); return e[0],e[1],quick_pd(e,a[3],a[4])
def _est(a): return nomp(*a)[:2]
@torch.no_grad()
def evaluate(net,bank,split,snr,cfg,N,pool,known,seed=0):
    T0,ms,K,e2e,last=cfg; U,V,al=[bank[f'{split}_{snr}_{q}'][:N] for q in('u','v','a')]; torch.manual_seed(1000*(snr+50)+seed); t=lambda z,d:torch.tensor(z,device=dev,dtype=d); O=[]
    s=torch.full((len(U),1),10**(-snr/20)/2**.5,device=dev); sc=(t(U,torch.float32),t(V,torch.float32),t(al,C64),s); kn=torch.full((len(U),1),known,device=dev); R=[]
    for i in range(0,len(U),250): R.append(rollout(net,tuple(z[i:i+250] for z in sc),T0,ms[:-1] if last else ms,K,e2e,kn[i:i+250])[:3]) if len(ms)-last>0 else None
    W,F,y=[torch.cat(z) for z in zip(*R)]; c=lambda z:z.cpu().numpy().astype(complex)
    if last:                                                         # last round aimed by the NOMP estimate instead of the network
        E=pool.map(_est,list(zip(c(y),c(W),c(F))),chunksize=8); pu,pv=[torch.tensor(np.array([e[q] for e in E]),device=dev,dtype=torch.float32) for q in(0,1)]
        a,b=net.beams(None,pu,pv,ms[-1],False); y=torch.cat([y,measure(a,b,*sc)],1); W,F=torch.cat([W,a],1),torch.cat([F,b],1)
    assert W.shape[1]==T0+sum(ms),(W.shape,cfg)
    return pool.map(_fin,list(zip(c(y),c(W),c(F),U,V)),chunksize=8)
def train(net,ema,mins,e2e,bs,lr,tag,out,seed):
    ps=[p for n_,p in net.named_parameters() if e2e or not n_.startswith('b')]; opt=torch.optim.AdamW(ps,lr,weight_decay=1e-4,betas=(.9,.98)); sca=torch.amp.GradScaler('cuda',enabled=dev=='cuda'); t0=time.time(); k=0; log=[]; r=np.random.default_rng([seed,e2e])
    while (e:=(time.time()-t0)/60/mins)<1:
        for q in opt.param_groups: q['lr']=lr*min(1,(k+1)/500)*(.02+.98*.5*(1+math.cos(math.pi*e)))
        T=int(r.choice([32,64])); T0=int(r.choice([8,16,24] if T==32 else [16,24,32,48])); m=int(r.choice([8,16] if T==32 else [16,24])); ms=[m]*((T-T0)//m); ms=ms or [T-T0]   # few, larger rounds: about 2x more steps per minute
        if (T-T0)%m and ms: ms[-1]+=(T-T0)-sum(ms)
        K=int(r.choice([3,4,6,8])); sc=scenes(bs); kn=torch.rand(bs,1,device=dev)<.5; Ls=rollout(net,sc,T0,ms,K,e2e,kn,label(*sc[:2]))[4]
        L=(Ls[-1]+.3*sum(Ls[:-1])/max(len(Ls)-1,1)) if e2e else sum(Ls)/len(Ls); opt.zero_grad(); sca.scale(L).backward(); sca.unscale_(opt); gn=nn.utils.clip_grad_norm_(ps,1.); sca.step(opt); sca.update(); k+=1; log.append(Ls[-1].item())
        with torch.no_grad():
            d=min(.999,(k+1)/(k+10))
            for a,b in zip(ema.parameters(),net.parameters()): a.lerp_(b,1-d)
        if k%(500 if mins>5 else 5)==0: print(f'{tag} step {k} {e*mins:.1f}min final-NLL {np.mean(log[-500:]):.3f} gn {gn:.2f} (uniform 8.318)',flush=True); torch.save(ema.state_dict(),f'{out}/{tag}_s{seed}.pt')
    torch.save(ema.state_dict(),f'{out}/{tag}_s{seed}.pt'); print(f'{tag} finished, {k} steps',f'peak GPU GB {torch.cuda.max_memory_allocated()/1e9:.1f}' if dev=='cuda' else '',flush=True); net.load_state_dict(ema.state_dict())
CF={32:[(8,(8,8,8)),(16,(8,8)),(16,(16,)),(16,(4,4,4,4)),(24,(8,))],64:[(16,(16,16,16)),(16,(8,)*6),(24,(8,)*5),(32,(16,16)),(32,(8,)*4),(48,(16,))]}
def main(seed,mA,mB,small=False):
    pool=Pool(os.cpu_count()); out='results'; os.makedirs(out,exist_ok=True); print('GPU',torch.cuda.get_device_name(0) if dev=='cuda' else 'none',torch.__version__,flush=True); bank=dict(np.load('bank.npz')); torch.manual_seed(seed)
    mk=lambda:Net(64,1,2).to(dev) if small else Net().to(dev); net,ema=mk(),mk(); ema.load_state_dict(net.state_dict()); print('params',sum(p.numel() for p in net.parameters())); bs=8 if small else 256
    val,NV,NT={},(8 if small else 300),(8 if small else 1000); snrs=(0,5) if small else (0,5,10); nets={}
    for tag,mi,e2e in(('A',mA,False),('B',mB,True)):
        train(net,ema,mi,e2e,bs,4e-4 if not e2e else 2e-4,tag,out,seed); nets[tag]=mk(); nets[tag].load_state_dict(ema.state_dict()); nets[tag].eval()
        for T in CF:
            for T0,ms in(CF[T][:2] if small else CF[T]):
                for K in((4,) if small else (3,4,6)):
                    for last in(0,1):
                        if last and len(ms)==1: continue
                        c=(T0,ms,K,e2e,last); val[tag,T,c]=[float(np.mean([x[2] for x in evaluate(nets[tag],bank,'val',s,c,NV,pool,True)])) for s in snrs]
    sel={}
    for tag in nets:
        for T in CF:
            c=max((k for k in val if k[0]==tag and k[1]==T),key=lambda k:np.mean(val[k])); sel[tag,T]=c[2]; print('[BEST]',seed,tag,T,c[2],[round(x,3) for x in val[c]],flush=True)
            for kn in(True,False):
                for s in((0,5) if small else (-5,0,5,10,15)):
                    R=evaluate(nets[tag],bank,'test',s,c[2],NT,pool,kn,seed=7+seed); np.savez_compressed(f'{out}/net_s{seed}_{tag}_{s}_{T}_{"known" if kn else "blind"}.npz',u=np.array([r[0] for r in R]),v=np.array([r[1] for r in R])); print('[RESULT]',seed,tag,'SNR',s,'T',T,'sigma known' if kn else 'sigma blind',round(float(np.mean([r[2] for r in R])),3),flush=True)
    json.dump({str(k):v for k,v in val.items()},open(f'{out}/net_val_s{seed}.json','w'),indent=0); json.dump({str(k):str(v) for k,v in sel.items()},open(f'{out}/net_sel_s{seed}.json','w'))
if __name__=='__main__': main(int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),len(sys.argv)>4); print('DONE')
