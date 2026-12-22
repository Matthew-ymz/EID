"""Rebuild matched c=1 trees. Reuse the same deterministic fits, including all bootstraps."""
import sys
from pathlib import Path
import argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import go

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=['rpt','spt_limit','spt_readout'])
    args=parser.parse_args()
    go(output=HERE/args.mode,multiplier=1.,mode=args.mode)
