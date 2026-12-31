"""Scores the full run with the benchmark authors' scorer, paired bootstrap, and applies the preregistered gate (PREREG.md).
usage: python score.py <classical results dir> [network results dir] [out.json]"""
import sys,json,glob,os,re,numpy as np
sys.path.insert(0,'D:/ai_ml_project/paper/evidence/new_results'); import common as C
cd=sys.argv[1]; nd=sys.argv[2] if len(sys.argv)>2 else None; out=sys.argv[3] if len(sys.argv)>3 else 'scored.json'
B=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'bank.npz')); REF=('["oracle"]','["fullsweep256"]')
def stats(u,v,bank): return C.scene_stats([C.uv_to_angles(a,b) for a,b in zip(u,v)],bank)
pd=lambda S: float(S[:,0].sum()/(S[:,0]+S[:,1]).sum())
R={}; cells={}
for snr in (-5,0,5,10,15):
    psi=B[f'test_{snr}_psi']; N=len(psi); bank=dict(psi=psi,phi=B[f'test_{snr}_phi'],L=np.full(N,3)); bi=np.random.default_rng(0).integers(0,N,(4000,N))
    bpd=lambda S: S[bi,0].sum(1)/(S[bi,0]+S[bi,1]).sum(1)
    for T in (32,64):
        z=np.load(f'{cd}/classical_{snr}_{T}.npz'); S={str(a):stats(z['u'][:,j],z['v'][:,j],bank) for j,a in enumerate(z['arms'])}
        r={k:pd(s) for k,s in S.items()}; best=max((k for k in r if k not in REF),key=r.get); d=dict(pd={k:round(x,4) for k,x in r.items()},best=best,dropped={k:int(s[:,2].sum()) for k,s in S.items() if s[:,2].any()})
        a=bpd(S[best])-bpd(S['["random"]']); d['best_minus_random']=[round(float(x),4) for x in (r[best]-r['["random"]'],*np.percentile(a,[2.5,97.5]))]
        if nd:
            for kn in ('known','blind'):
                for tag in 'AB':
                    fs=sorted(glob.glob(f'{nd}/net_s*_{tag}_{snr}_{T}_{kn}.npz')); 
                    if not fs: continue
                    SS=[stats(*(np.load(f)[k] for k in 'uv'),bank) for f in fs]; diff=np.mean([bpd(s) for s in SS],0)-bpd(S[best]); p=[pd(s) for s in SS]
                    d[f'net_{tag}_{kn}']=dict(seeds=[round(x,4) for x in p],mean=round(float(np.mean(p)),4),diff=round(float(np.mean(p)-r[best]),4),ci=[round(float(x),4) for x in np.percentile(diff,[2.5,97.5])])
        R[f'{snr}_{T}']=d; print(f'{snr:>3} dB T={T}',{k:round(x,3) for k,x in r.items()},'best',best,d['best_minus_random'],*[f"\n     {k}: {d[k]}" for k in d if k.startswith('net')],flush=True)
if nd:
    val={}                                                              # phase chosen on validation, averaged over seeds
    for f in glob.glob(f'{nd}/net_val_s*.json'):
        print(os.path.basename(f),str(json.load(open(f)))[:300])
    for tag in 'AB':
        g=[R[f'{s}_{T}'].get(f'net_{tag}_known') for s in (0,5,10) for T in (32,64)]
        if all(g):
            w=sum(x['diff']>=.05 and x['ci'][0]>0 for x in g); l=sum(x['ci'][1]<0 for x in g); R[f'gate_{tag}']=dict(wins=w,losses=l,seeds=len(g[0]['seeds']),go=bool(w>=3 and l==0)); print('GATE',tag,R[f'gate_{tag}'])
json.dump(R,open(out,'w'),indent=1)
