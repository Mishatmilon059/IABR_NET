import glob,os,shutil,subprocess,sys,torch
d=os.path.dirname(glob.glob('/kaggle/input/**/dec.py',recursive=True)[0]); c='/kaggle/working/code'; shutil.copytree(d,c,dirs_exist_ok=True); os.makedirs('/kaggle/working/results',exist_ok=True)
if not os.path.exists(c+'/results'): os.symlink('/kaggle/working/results',c+'/results')
n=torch.cuda.device_count(); print('GPU count',n,flush=True)
P=[subprocess.Popen([sys.executable,'-u','net.py',str(s),'240','200'],cwd=c,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(s))) for s in range(min(n,2))]
r=[p.wait() for p in P]; print('exit codes',r)
if any(r): sys.exit(1)
print('DONE')
