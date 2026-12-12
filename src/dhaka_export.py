"""Standalone synthetic export, independent of private checkpoints."""
import argparse
from pathlib import Path
import numpy as np
import torch
from src.dhaka_channel import CASES, ROUTES, T, HISTORY, TARGET, track, observations, power


def export(dest,device):
    dest.mkdir(parents=True,exist_ok=False)
    tracks = [track(k,j) for k in ROUTES for j in range(8)]
    for case,(sigma,*_) in CASES.items():
        p = power(tracks,case,device)
        np.savez_compressed(dest/f'{case}.npz',seconds=T,history=HISTORY,target=TARGET,
            gps_lat_lon=np.stack([observations(a,sigma)[:,:,[0,1,3,4]] for a in tracks]),
            rx_ne_m=np.stack([a['rx'] for a in tracks]),tx_ne_m=np.stack([a['tx'] for a in tracks]),
            rx_heading_rad=np.stack([a['heading'] for a in tracks]),
            scatter_ne_m=np.stack([a['scatter'] for a in tracks]),
            power_dbm=p,optimal_id=p.argmax(2),route=np.repeat(list(ROUTES),8))
        print(case,p.shape,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination',type=Path,help='New directory, never an existing export')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    export(args.destination,args.device)
