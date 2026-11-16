"""Run each existing independent task once; never silently retry failures."""
import concurrent.futures,multiprocessing,subprocess,os,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent;results=root/'results';results.mkdir(exist_ok=True)
def one(i):
 path=results/f'task_{i:03d}.json'
 if path.exists(): return i,'existing',0
 p=subprocess.run([sys.executable,str(root/'run.py'),'--index',str(i),'--out',str(path)],capture_output=True,text=True,env=os.environ.copy())
 return i,p.stdout.strip() if p.returncode==0 else 'FAILED '+p.stderr[-3000:],p.returncode
if __name__=='__main__':
 t=time.monotonic();failed=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as e:
  for i,msg,code in e.map(one,range(100)):
   print(i,msg,flush=True)
   if code:failed.append(i)
 print('complete',round(time.monotonic()-t,1),'failed',failed,flush=True)
 if failed:raise SystemExit(1)
