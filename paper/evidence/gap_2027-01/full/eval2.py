"""usage: eval2.py eval <seed> <ckpt> | nonadapt <seed> <minutes> | both with trailing 'small'. Re-tunes the schedule on validation with the fixed rollout, then fresh scenes (test2)."""
import sys
import net as N
from net import *
def select_and_test(net,seed,name,cfgs,pool,bank,nv,nt):
    val={}
    for T in cfgs:
        for c in cfgs[T]: val[T,c]=[float(np.mean([x[2] for x in evaluate(net,bank,'val',s,c,nv,pool,True)])) for s in(0,5,10)]
        c=max((k[1] for k in val if k[0]==T),key=lambda c:np.mean(val[T,c])); print('[BEST]',name,seed,T,c,[round(x,3) for x in val[T,c]],flush=True)
        for kn in(True,False):
            for s in(0,5,10,-5,15):
                R=evaluate(net,bank,'test2',s,c,nt,pool,kn,seed=77+seed); np.savez_compressed(f'results/{name}_s{seed}_{s}_{T}_{"known" if kn else "blind"}.npz',u=np.array([r[0] for r in R]),v=np.array([r[1] for r in R])); print('[RESULT]',name,seed,s,T,'known' if kn else 'blind',round(float(np.mean([r[2] for r in R])),3),flush=True)
    json.dump({str(k):v for k,v in val.items()},open(f'results/{name}_val2_s{seed}.json','w'),indent=0)
class NA(Net):                                                       # non-adaptive: all T beams learned in advance, a separate codebook for each T
    def __init__(s,*a):
        super().__init__(*a); s.cw,s.cf=nn.Parameter(torch.rand(96,16)*2*math.pi),nn.Parameter(torch.rand(96,16)*2*math.pi)
    def first(s,B,T0): o={32:0,64:32}[T0]; p=lambda c:torch.polar(torch.full((T0,16),.25,device=dev),c[o:o+T0]).expand(B,-1,-1); return p(s.cw),p(s.cf)
def train_na(net,ema,mins,bs,seed):
    ps=[p for n_,p in net.named_parameters() if not n_.startswith('b')]; opt=torch.optim.AdamW(ps,4e-4,weight_decay=0.,betas=(.9,.98)); sca=torch.amp.GradScaler('cuda',enabled=dev=='cuda'); t0=time.time(); k=0; log=[]; r=np.random.default_rng([seed,9])
    while (e:=(time.time()-t0)/60/mins)<1:
        for q in opt.param_groups: q['lr']=4e-4*min(1,(k+1)/500)*(.02+.98*.5*(1+math.cos(math.pi*e)))
        T=int(r.choice([32,64])); sc=scenes(bs); L=rollout(net,sc,T,[],3,False,torch.rand(bs,1,device=dev)<.5,label(*sc[:2]))[4][-1]
        opt.zero_grad(); sca.scale(L).backward(); sca.unscale_(opt); nn.utils.clip_grad_norm_(ps,1.); sca.step(opt); sca.update(); k+=1; log.append(L.item()); d=min(.999,(k+1)/(k+10))
        with torch.no_grad():
            for a,b in zip(ema.parameters(),net.parameters()): a.lerp_(b,1-d)
        if k%(1000 if mins>5 else 5)==0: print(f'NA step {k} {e*mins:.0f}min NLL {np.mean(log[-1000:]):.3f}',flush=True); torch.save(ema.state_dict(),f'results/NA_s{seed}.pt')
    torch.save(ema.state_dict(),f'results/NA_s{seed}.pt'); print('NA finished',k)
def test_na(net,seed,pool,bank,nt):
    for T in(32,64):
        for s in(0,5,10,-5,15):
            U,V,al=[bank[f'test2_{s}_{q}'][:nt] for q in('u','v','a')]; torch.manual_seed(5000+s+seed); t=lambda z,d:torch.tensor(z,device=dev,dtype=d)
            with torch.no_grad(): W,F=net.first(len(U),T); y=measure(W,F,t(U,torch.float32),t(V,torch.float32),t(al,C64),torch.full((len(U),1),10**(-s/20)/2**.5,device=dev))
            c=lambda z:z.cpu().numpy().astype(complex); R=pool.map(N._fin,list(zip(c(y),c(W),c(F),U,V)),chunksize=8)
            np.savez_compressed(f'results/nonadapt_s{seed}_{s}_{T}_known.npz',u=np.array([r[0] for r in R]),v=np.array([r[1] for r in R])); print('[RESULT] nonadapt',seed,s,T,round(float(np.mean([r[2] for r in R])),3),flush=True)
if __name__=='__main__':
    small=sys.argv[-1]=='small'; pool=Pool(2); bank=dict(np.load('bank2.npz')); os.makedirs('results',exist_ok=True); seed=int(sys.argv[2]); nv,nt=(6,6) if small else (300,2000)
    if sys.argv[1]=='eval':
        net=Net().to(dev); net.load_state_dict(torch.load(sys.argv[3],map_location=dev)); net.eval()
        cf={T:[(T0,ms,K,True,l) for T0,ms in CF[T] for K in(3,4,6) for l in(0,1) if not(l and len(ms)==1)] for T in CF}
        select_and_test(net,seed,'net',{T:v[:9:4] for T,v in cf.items()} if small else cf,pool,bank,nv,nt)
    else:
        torch.manual_seed(900+seed); mk=lambda:NA(64,1,2).to(dev) if small else NA().to(dev); net,ema=mk(),mk(); ema.load_state_dict(net.state_dict()); train_na(net,ema,float(sys.argv[3]),8 if small else 256,seed); test_na(ema,seed,pool,bank,nt)
    print('DONE')
