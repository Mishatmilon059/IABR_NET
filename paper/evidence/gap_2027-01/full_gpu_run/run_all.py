"""One command for everything. Safe to stop and start again: finished parts are skipped, training continues from its last save.
  python run_all.py smoke    tiny end-to-end test (few minutes), writes only to smoke_results/
  python run_all.py bench    measures this GPU and prints the expected training hours
  python run_all.py all      the full run
  python run_all.py status   what is finished
options: --gpus 0,1 (default: all)   --per-gpu 1 (jobs at once on one GPU)   --scale 1.0 (training length; choose BEFORE the first start)"""
import sys,os,subprocess,time,json,shutil,argparse,platform
ap=argparse.ArgumentParser(); ap.add_argument('cmd',choices=['smoke','bench','all','status']); ap.add_argument('--gpus'); ap.add_argument('--per-gpu',type=int,default=1); ap.add_argument('--scale',type=float,default=1.0); ap.add_argument('--allow-cpu',action='store_true'); a=ap.parse_args()
os.chdir(os.path.dirname(os.path.abspath(__file__))); small=a.cmd=='smoke'; OUT='smoke_results' if small else 'results'
ENV=dict(os.environ,IABR_OUT=OUT,IABR_SMALL='1' if small else '0',IABR_SCALE=str(a.scale),PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8')
if small: ENV.update(IABR_WORKERS='2',IABR_EVAL_WORKERS='2')
GPU=[f'train {s}' for s in((10,) if small else (10,11,12))]+[f'prev {s}' for s in((0,) if small else (0,1))]+['na 10']
if not small: GPU=[GPU[0],GPU[3],GPU[4],*GPU[1:3],GPU[5]]
flag=lambda j:f"{OUT}/done_{j.replace(' ','_')}"
ALL=GPU+['classical pure','classical cb','score']
def status(): [print(('done   ' if os.path.exists(flag(j)) else 'waiting'),j) for j in ALL]
def start(j,gpu=None):
    k,*r=j.split(); cmd=[sys.executable,'-u']+(['classical.py',*r] if k=='classical' else ['score.py',OUT] if k=='score' else ['gpu_job.py',k,*r]); e=dict(ENV)
    if gpu is not None: e['CUDA_VISIBLE_DEVICES']=str(gpu)
    f=open(f"{OUT}/logs/{j.replace(' ','_')}.log",'a',encoding='utf-8'); f.write(f'\n===== {time.ctime()} {j} gpu={gpu}\n'); f.flush(); print(time.strftime('%d %b %H:%M'),'START',j,f'(GPU {gpu})' if gpu is not None else '',flush=True); return subprocess.Popen(cmd,env=e,stdout=f,stderr=subprocess.STDOUT)
def main():
    import torch
    ng=torch.cuda.device_count(); gpus=a.gpus.split(',') if a.gpus else [str(i) for i in range(ng)]
    if a.cmd=='status': return status()
    if not ng and not small and not a.allow_cpu: sys.exit('No CUDA GPU found. Install the CUDA build of PyTorch (see README.md).')
    os.makedirs(f'{OUT}/logs',exist_ok=True)
    if a.cmd=='bench': return subprocess.call([sys.executable,'gpu_job.py','bench'],env=dict(ENV,CUDA_VISIBLE_DEVICES=gpus[0]) if ng else ENV)
    if small: shutil.rmtree(OUT); os.makedirs(f'{OUT}/logs')
    sf=f'{OUT}/settings.json'
    if os.path.exists(sf): assert json.load(open(sf))['scale']==a.scale,f'this run was started with --scale {json.load(open(sf))["scale"]}; use the same value'
    else: json.dump(dict(scale=a.scale,started=time.ctime(),python=sys.version,torch=torch.__version__,gpus=[torch.cuda.get_device_name(i) for i in range(ng)],cpu=os.cpu_count(),system=platform.platform()),open(sf,'w'),indent=1)
    slots=[g for _ in range(a.per_gpu) for g in(gpus if ng else [None])]; left=[j for j in ALL if not os.path.exists(flag(j))]; run={}; bad=[]; done=lambda j:os.path.exists(flag(j))
    try:
        while left or run:
            for j in list(left):
                cpu=j.startswith('classical'); free=[s for s in range(len(slots)) if s not in [x[1] for x in run.values()]]
                ready=j=='classical pure' or (j=='classical cb' and done('classical pure') and all(done(g) for g in GPU if g.startswith('train'))) or (j=='score' and all(done(x) for x in ALL[:-1])) or (j in GPU and free)
                if ready and not (small and run): s=free[0] if j in GPU else None; run[j]=(start(j,slots[s] if s is not None else None),s); left.remove(j)
            time.sleep(1 if small else 10)
            for j,(p,s) in list(run.items()):
                if p.poll() is None: continue
                del run[j]; ok=p.returncode==0; print(time.strftime('%d %b %H:%M'),'DONE ' if ok else f'FAILED (see {OUT}/logs)',j,flush=True)
                if ok: open(flag(j),'w').write(time.ctime())
                else: bad.append(j)
            if bad and not run and not any(j in GPU or j=='classical pure' for j in left): break
    except KeyboardInterrupt:
        for p,_ in run.values(): p.terminate()
        sys.exit('Stopped. Run the same command again to continue.')
    if bad: sys.exit(f'Failed: {bad}. Fix the cause and run the same command again; finished parts are kept.')
    shutil.make_archive(f'{OUT}_to_send','zip','.',OUT); print(f'ALL DONE. Table: {OUT}/RESULTS_TABLE.md   Send back: {OUT}_to_send.zip')
if __name__=='__main__': main()
