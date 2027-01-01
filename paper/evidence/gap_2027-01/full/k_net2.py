import glob,os,shutil,subprocess,sys,torch
d=os.path.dirname(glob.glob('/kaggle/input/**/dec.py',recursive=True)[0]); c='/kaggle/working/code'; shutil.copytree(d,c,dirs_exist_ok=True); os.makedirs('/kaggle/working/results',exist_ok=True)
if not os.path.exists(c+'/results'): os.symlink('/kaggle/working/results',c+'/results')
n=torch.cuda.device_count(); print('GPU count',n,flush=True); assert n==2
py=sys.executable+' -u '; J=[py+'net.py 2 240 200 && '+py+'eval2.py eval 2 results/B_s2.pt', py+'eval2.py eval 0 B_s0.pt && '+py+'eval2.py eval 1 B_s1.pt && '+py+'eval2.py nonadapt 0 200']
P=[subprocess.Popen(j,shell=True,cwd=c,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i))) for i,j in enumerate(J)]
r=[p.wait() for p in P]; print('exit codes',r)
if any(r): sys.exit(1)
print('DONE')
