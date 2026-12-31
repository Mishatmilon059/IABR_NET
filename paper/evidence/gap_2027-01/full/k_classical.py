import glob,os,shutil,subprocess,sys
d=os.path.dirname(glob.glob('/kaggle/input/**/dec.py',recursive=True)[0]); c='/kaggle/working/code'; shutil.copytree(d,c,dirs_exist_ok=True); os.makedirs('/kaggle/working/results',exist_ok=True)
if not os.path.exists(c+'/results'): os.symlink('/kaggle/working/results',c+'/results')
r=subprocess.run([sys.executable,'-u']+['classical_run.py', 'bank.npz'],cwd=c).returncode
if r: sys.exit(r)
print('DONE')
