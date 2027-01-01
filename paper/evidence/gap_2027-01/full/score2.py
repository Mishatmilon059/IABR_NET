"""Scores the confirmation run on fresh scenes (bank2, split test2, 2000 per SNR) with the authors' scorer and a paired bootstrap (4000).
usage: python score2.py <classical2 dir> <net dir> <out.json>
net - classical: vs the best PURELY classical arm (preregistered comparison). net - cb: vs classical adaptation started from the network's learned first beams.
net - nonadapt: vs a fully learned fixed codebook + NOMP. In the first two the best arm is picked on the test scenes, which favours the classical side."""
import sys,json,glob,os,re,numpy as np
sys.path.insert(0,'D:/ai_ml_project/paper/evidence/new_results'); import common as C
cd,nd,out=sys.argv[1:4]; B=np.load('bank2.npz'); REF=('["oracle"]','["fullsweep256"]'); O={}
pd=lambda S: float(S[:,0].sum()/(S[:,0]+S[:,1]).sum())
for snr in (-5,0,5,10,15):
    psi=B[f'test2_{snr}_psi']; N=len(psi); bank=dict(psi=psi,phi=B[f'test2_{snr}_phi'],L=np.full(N,3)); bi=np.random.default_rng(0).integers(0,N,(4000,N)); assert N==2000
    st=lambda u,v: C.scene_stats([C.uv_to_angles(a,b) for a,b in zip(u,v)],bank)
    bp=lambda S: S[bi,0].sum(1)/(S[bi,0]+S[bi,1]).sum(1)
    def cmp(SS,S2): d=np.mean([bp(s) for s in SS],0)-bp(S2); return [round(float(x),4) for x in (np.mean([pd(s) for s in SS])-pd(S2),*np.percentile(d,[2.5,97.5]))]
    for T in (32,64):
        z=np.load(f'{cd}/classical2_{snr}_{T}.npz'); assert z['u'].shape[0]==N; S={str(a):st(z['u'][:,j],z['v'][:,j]) for j,a in enumerate(z['arms'])}; r={k:pd(s) for k,s in S.items()}
        b=max((k for k in r if k not in REF and '"cb' not in k),key=r.get); c=max((k for k in r if '"cb' in k),key=r.get)
        d=dict(pd={k:round(x,4) for k,x in r.items()},best=b,best_cb=c,cb_minus_classical=cmp([S[c]],S[b]))
        na=sorted(glob.glob(f'{nd}/nonadapt_s*_{snr}_{T}_known.npz')); NA=[st(*(np.load(f)[k] for k in 'uv')) for f in na]
        if NA: d['nonadapt']=[round(pd(s),4) for s in NA]
        for kn in ('known','blind'):
            fs=sorted(glob.glob(f'{nd}/net_s*_{snr}_{T}_{kn}.npz'))
            if not fs: continue
            SS=[st(*(np.load(f)[k] for k in 'uv')) for f in fs]; d[kn]=dict(seeds=[round(pd(s),4) for s in SS],mean=round(float(np.mean([pd(s) for s in SS])),4),vs_classical=cmp(SS,S[b]),vs_cb=cmp(SS,S[c]),vs_fullsweep=cmp(SS,S[REF[1]]))
            if NA: d[kn]['vs_nonadapt']=cmp(SS,NA[0])
        O[f'{snr}_{T}']=d; print(f'{snr:>3} dB T={T} rand {r["""["random"]"""]:.3f} classical {r[b]:.3f} {b} | cb {r[c]:.3f} {c} {d["cb_minus_classical"]} | sweep {r[REF[1]]:.3f} oracle {r[REF[0]]:.3f} NA {d.get("nonadapt")}',*[f'\n      {k}: {d[k]}' for k in ('known','blind') if k in d],flush=True)
for kn in ('known','blind'):
    g=[O[f'{s}_{T}'].get(kn) for s in (0,5,10) for T in (32,64)]
    if all(g):
        for ref in ('vs_classical','vs_cb','vs_nonadapt'):
            if all(ref in x for x in g): O[f'count_{kn}_{ref}']=dict(seeds=len(g[0]['seeds']),wins=sum(x[ref][0]>=.05 and x[ref][1]>0 for x in g),positive=sum(x[ref][1]>0 for x in g),losses=sum(x[ref][2]<0 for x in g)); print(kn,ref,O[f'count_{kn}_{ref}'])
json.dump(O,open(out,'w'),indent=1)
