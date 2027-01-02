import glob,os,shutil,subprocess,sys
d=os.path.dirname(glob.glob('/kaggle/input/**/run_all.py',recursive=True)[0]); c='/tmp/pkg'; shutil.copytree(d,c); os.makedirs(c+'/prev_models',exist_ok=True)
for f in glob.glob(c+'/B_s*.pt'): shutil.move(f,c+'/prev_models/')
ok=True
for a in(['check_resume.py'],['run_all.py','smoke'],['run_all.py','bench']):
    r=subprocess.run([sys.executable,'-u',*a],cwd=c); print(a,'exit',r.returncode,flush=True); ok&=r.returncode==0
for f in glob.glob(c+'/smoke_results/logs/*.log'): print('==',f,open(f).read()[-1200:] if not ok else 'ok')
if not ok: sys.exit(1)
print('DONE')
