"""Additional cells of the frozen paired RW-EI comparison; no interpolation."""
import argparse,hashlib,json,os
from pathlib import Path
import run
N0=(1000,8000,32000); R0=(0.,.5,.9)
N_ALL=(1000,2000,4000,8000,16000,32000,64000)
R_ALL=(0.,.15,.3,.5,.7,.8,.9)
CELLS=sorted((set((n,r) for n in N_ALL for r in R0)|set((n,r) for n in N0 for r in R_ALL))-set((n,r) for n in N0 for r in R0))
assert len(CELLS)==24

def task(i):
    if not 0<=i<720:raise ValueError(i)
    n,r=CELLS[i//30]
    return ('confirm','original',20000+i%30,n,r)

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--truth',type=Path,required=True);a=p.parse_args()
    run.task=task
    row=run.run(a.task,json.loads(a.truth.read_text()));row['role']='densify';row['task']=900+a.task
    row['extension_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2,allow_nan=False));os.replace(tmp,a.output)
    print(json.dumps(row),flush=True)
if __name__=='__main__':main()
