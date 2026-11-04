import json
from pathlib import Path
import run
levels=(.1,.2,.3,.4,.6,.8,1.)
results={}
for sigma in levels:
    base=run.old.oracle_ei_quadrature(noise_sd=sigma,nodes=96,y_points=3000)
    check=run.old.oracle_ei_quadrature(noise_sd=sigma,nodes=144,y_points=6000)
    if abs(base-check)>0.001:raise ArithmeticError(f'quadrature resolution not stable: {sigma}: {base} {check}')
    results[str(sigma)]={'ei_bits':base,'check_144_nodes_6000_y':check,'absolute_difference':abs(base-check),'base_nodes':96,'base_y_points':3000,'tail_sigma':8}
    print(sigma,base,check,abs(base-check),flush=True)
Path(__file__).with_name('truth_noise.json').write_text(json.dumps(results,indent=2,allow_nan=False))
