"""Final tables and the gate written in PLAN.md. usage: python score.py [results dir]. Works on partial results too. Writes scored.json and RESULTS_TABLE.md.
The best classical arm is picked on the TEST scenes, which favours the classical side. CIs: paired bootstrap over scenes, 4000 draws."""
import sys,json,glob,os,re
from dec import *
D=sys.argv[1] if len(sys.argv)>1 else os.environ.get('IABR_OUT','results'); B=np.load('bank3.npz'); O={}; rows=[]; REF=('random','oracle','fullsweep256')
def main():
    for d in DELTAS:
        for snr in SNRS:
            for T in TS:
                pz=f'{D}/classical_pure_{snr}_{T}_{d}.npz'
                if not os.path.exists(pz): continue
                z=np.load(pz); N=len(z['u']); psi,phi=B[f'test_{snr}_psi'][:N],B[f'test_{snr}_phi'][:N]; bi=np.random.default_rng(0).integers(0,N,(4000,N)); bp=lambda h:h[bi].mean(1)/6; pd=lambda h:float(h.mean()/6)
                arms=lambda z:{str(a):hits(z['u'][:,j],z['v'][:,j],psi,phi) for j,a in enumerate(z['arms'])}; H=arms(z); pure={k:h for k,h in H.items() if json.loads(k)[0] not in REF}; b=max(pure,key=lambda k:pd(pure[k])); c=dict(classical=pd(pure[b]),classical_arm=b,**{k:pd(H[json.dumps([k])]) for k in REF}); ref=dict(classical=pure[b])
                p=f'{D}/classical_cb_{snr}_{T}_{d}.npz'
                if os.path.exists(p): h=arms(np.load(p)); k=max(h,key=lambda k:pd(h[k])); c.update(cb=pd(h[k]),cb_arm=k); ref['cb']=h[k]
                net=lambda pat:[hits(q['u'],q['v'],psi,phi) for f in sorted(glob.glob(f'{D}/net_{pat}_{snr}_{T}_{d}_known.npz')) for q in [np.load(f)]]
                na=net('NA_s*'); 
                if na: ref['fixed_beams']=na[0]; c['fixed_beams']=pd(na[0])
                old=net('v1_s*'); 
                if old: c['old_net']=float(np.mean([pd(h) for h in old]))
                new=net('v2_s*')
                if new:
                    c['net']=float(np.mean([pd(h) for h in new])); c['net_seeds']=[pd(h) for h in new]; m=np.mean([bp(h) for h in new],0)
                    for k,h in ref.items(): c[f'diff_{k}']=[c['net']-pd(h),*map(float,np.percentile(m-bp(h),[2.5,97.5]))]
                    if old: c['diff_old_net']=[c['net']-c['old_net'],*map(float,np.percentile(m-np.mean([bp(h) for h in old],0),[2.5,97.5]))]
                    bl=[hits(q['u'],q['v'],psi,phi) for f in sorted(glob.glob(f'{D}/net_v2_s*_{snr}_{T}_{d}_blind.npz')) for q in [np.load(f)]]
                    if bl: c['net_blind']=float(np.mean([pd(h) for h in bl]))
                O[f'{snr}_{T}_{d}']=c; f=lambda k:f'{c[k]:.3f}' if k in c else '-'; g=lambda k:'{:+.3f} [{:+.3f}, {:+.3f}]'.format(*c[k]) if k in c else '-'
                rows.append(f"| {d} | {snr} | {T} | {f('random')} | {f('classical')} | {f('cb')} | {f('fixed_beams')} | {f('old_net')} | **{f('net')}** | {f('net_blind')} | {g('diff_classical')} | {g('diff_cb')} | {f('fullsweep256')} | {f('oracle')} |")
    G={}
    for d in(0,5):
        cells=[O.get(f'{s}_{T}_{d}',{}) for s in(-5,0,5) for T in TS]
        if all('diff_classical' in c and 'diff_cb' in c for c in cells):
            ns=min(len(c['net_seeds']) for c in cells); w=sum(c['diff_classical'][0]>=.05 and c['diff_classical'][1]>0 and min(c['net_seeds'])>c['classical'] for c in cells); a=sum(c['diff_cb'][1]>0 for c in cells); l=sum(c['diff_classical'][2]<0 for c in cells)
            G[f'{d}deg']=dict(seeds=ns,wins_of_6=w,beats_learned_first_beams_of_6=a,losses=l,ok=bool(ns>=3 and w>=4 and a>=4 and l==0))
    O['gate']=dict(G,PASS=bool(len(G)==2 and all(g['ok'] for g in G.values())) if len(G)==2 else 'incomplete'); json.dump(O,open(f'{D}/scored.json','w'),indent=1)
    t='# Results (Pd, authors\' scorer, fresh test scenes)\n\nGate: `'+json.dumps(O['gate'])+'`\n\n| phase error (deg) | SNR | pilots | random | best classical | classical + learned first beams | fixed learned beams | old network | new network | new, noise unknown | new - classical [95% CI] | new - classical with learned first beams | 256-beam sweep | oracle |\n|'+'---|'*14+'\n'+'\n'.join(rows)+'\n\nOracle is not reachable. Oracle, sweep and random use the same NOMP decoder.\n'
    open(f'{D}/RESULTS_TABLE.md','w',encoding='utf-8').write(t); print(t)
if __name__=='__main__': main()
