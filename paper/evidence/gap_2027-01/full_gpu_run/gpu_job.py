"""One GPU job. usage: gpu_job.py train <seed> | prev <seed> | na <seed> | bench"""
import sys,os,json,time,glob
def main():
    import numpy as np, torch; from multiprocessing import Pool; import net as N; from dec import SNRS,TS,DELTAS,save_npz
    OUT=os.environ.get('IABR_OUT','results'); S=os.environ.get('IABR_SMALL')=='1'; os.makedirs(OUT,exist_ok=True); dev=N.dev; mode=sys.argv[1]; seed=int(sys.argv[2]) if len(sys.argv)>2 else 0
    scale=float(os.environ.get('IABR_SCALE',1)); SA,SB,SN=(4,4,4) if S else [int(x*scale) for x in(30000,40000,60000)]; bs=8 if S else 256; le=2 if S else 500
    print('GPU',torch.cuda.get_device_name(0) if dev=='cuda' else 'NONE (CPU)',torch.__version__,mode,seed,flush=True); torch.backends.cuda.matmul.allow_tf32=True
    a=(64,1,2) if S and mode!='prev' else (); mk=lambda C:C(*a).to(dev); torch.manual_seed(seed)
    def fit(C,steps,md,lr,tag,init=None):
        net,ema=mk(C),mk(C)
        if init is not None: net.load_state_dict(init)
        ema.load_state_dict(net.state_dict()); p=f'{OUT}/model_{tag}.pt'
        if os.path.exists(p): net.load_state_dict(torch.load(p,map_location=dev)); return net
        N.train(net,ema,steps,md,bs,lr,tag,OUT,seed,le); torch.save(net.state_dict(),p+'.tmp'); os.replace(p+'.tmp',p); os.remove(f'{OUT}/state_{tag}.pt'); return net
    if mode=='bench':
        o={}; r=np.random.default_rng(0)
        for md,st in(('A',SA),('B',SB),('NA',SN)):
            net,ema=mk(N.NA if md=='NA' else N.Net),mk(N.NA if md=='NA' else N.Net); d=f'{OUT}/bench_tmp'; os.makedirs(d,exist_ok=True); n=4 if S else 40
            N.train(net,ema,n,md,bs,1e-4,f'w{md}',d,1,n); t=time.time(); N.train(net,ema,3*n,md,bs,1e-4,f'w{md}',d,1,2*n); o[md]=2*n/(time.time()-t)*60
        h=dict(one_seed_hours=(SA/o['A']+SB/o['B'])/60,control_hours=SN/o['NA']/60); h['all_training_hours_on_one_gpu']=3*h['one_seed_hours']+h['control_hours']
        import shutil; shutil.rmtree(f'{OUT}/bench_tmp')
        print('steps per minute',{k:round(v) for k,v in o.items()},'\nESTIMATE (training only)',{k:round(v,1) for k,v in h.items()},f"\npeak GPU memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB" if dev=='cuda' else ''); json.dump(dict(rate=o,**h),open(f'{OUT}/bench.json','w')); return
    bank=dict(np.load('bank3.npz')); nv,nt=(6,6) if S else (300,2000); snrs=(0,) if S else SNRS
    if mode=='na': net,name,cf=fit(N.NA,SN,'NA',4e-4,f'NA_s{seed}'),f'NA_s{seed}',{T:[(T,(),3,0)] for T in TS}
    else:
        if mode=='prev': net=mk(N.Net); net.load_state_dict(torch.load(f'prev_models/B_s{seed}.pt',map_location=dev)); name=f'v1_s{seed}'
        else:
            A=fit(N.Net,SA,'A',4e-4,f'A_s{seed}'); net=fit(N.Net,SB,'B',2e-4,f'B_s{seed}',A.state_dict()); name=f'v2_s{seed}'
            with torch.no_grad(): W,F=net.first(1,48); save_npz(f'{OUT}/codebook_{name}.npz',W=W[0].cpu().numpy(),F=F[0].cpu().numpy())
        cf={T:[(T0,ms,K,l) for T0,ms in N.CF[T] for K in(3,4,6) for l in(0,1) if not(l and len(ms)==1)] for T in TS}
        if S: cf={T:v[::9] for T,v in cf.items()}
    net.eval()
    with Pool(int(os.environ.get('IABR_EVAL_WORKERS',0)) or max(2,min(16,(os.cpu_count() or 4)//2))) as pool:
        for T in TS:
            sp=f'{OUT}/schedule_{name}_{T}.json'
            if not os.path.exists(sp):                               # one schedule per pilot count, chosen on validation at -5..10 dB, phase error 0 and 5 deg
                val=[[float(N.evaluate(net,bank,'val',s,d,c,nv,pool,True,seed)[2]) for s in snrs if s<15 for d in(0,5)] for c in cf[T]] if len(cf[T])>1 else [[0]]; j=int(np.argmax([np.mean(v) for v in val])); json.dump(dict(configs=cf[T],val=val,chosen=j),open(sp+'.tmp','w')); os.replace(sp+'.tmp',sp)
            z=json.load(open(sp)); c=z['configs'][z['chosen']]; c=(c[0],tuple(c[1]),c[2],c[3]); print('[BEST]',name,T,c,flush=True)
            for kn in('known','blind'):
                for s in snrs:
                    for d in DELTAS:
                        p=f'{OUT}/net_{name}_{s}_{T}_{d}_{kn}.npz'
                        if os.path.exists(p) or (kn=='blind' and d in(1,2)) or (kn=='blind' and mode=='na'): continue
                        U,V,pd,used=N.evaluate(net,bank,'test',s,d,c,nt,pool,kn=='known',seed); assert used==T; save_npz(p,u=U,v=V); print(f'[RESULT] {name} {s} dB T={T} phase {d} deg noise {kn}: {pd:.3f}',flush=True)
    print('DONE')
if __name__=='__main__': main()
