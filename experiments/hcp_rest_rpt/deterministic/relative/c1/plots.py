"""Plots of recomputed c=1 trees. Use identical layout and post-hoc network names."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from figure import plt,panel,finish,ROOT

specs=[('rpt','RPT    /    Deterministic response'),
       ('spt_limit','SPT    /    Isotropic small-noise limit'),
       ('spt_readout','SPT    /    Readout SD = 0.1')]

def draw():
    for mode,title in specs:
        f=plt.figure(figsize=(14,7.6))
        panel(f,HERE/mode,.30,.60,title+'    /    c = 1',True,highlight=True)
        finish(f,mode,output=HERE,pdf=True)
    for other,name,caption in [(HERE/'spt_limit','rpt_spt','b    SPT    /    c = 1    /    Small-noise limit'),
                               (HERE/'spt_readout','rpt_spt_readout','b    SPT    /    c = 1    /    Readout SD = 0.1'),
                               (ROOT,'tolerance','a    RPT    /    c = 2')]:
        f=plt.figure(figsize=(13.5,10.4))
        if name=='tolerance':
            panel(f,other,.617,.319,caption,False)
            panel(f,HERE/'rpt',.155,.319,'b    RPT    /    c = 1',False,highlight=True)
        else:
            panel(f,HERE/'rpt',.617,.319,'a    RPT    /    c = 1    /    Deterministic response',False,highlight=True)
            panel(f,other,.155,.319,caption,False,highlight=True)
        finish(f,name,output=HERE,pdf=name=='rpt_spt')
if __name__=='__main__':
    draw()
