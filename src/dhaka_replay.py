"""Recompute all synthetic outcomes on CPU using only public beam IDs."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from src.dhaka_channel import OUT, ROUTES, CASES, ROOT, geometry, observations, power, track
from src.dhaka_score import arrays, main, digest


def pack():
    _,data = arrays()
    ids = {k+'_'+name:a.astype('uint8') for k,fold in data.items() if k.startswith('fold')
           for name,a in fold.items()}
    np.savez_compressed(OUT/'synthetic_ids.npz',**ids)


def reconstruct():
    meta = json.loads((OUT/'receipt.json').read_text())
    for name,h in meta['sources'].items():
        assert digest(ROOT/name)==h
    tracks = [track(k,j) for k in ROUTES for j in range(8)]
    g = np.concatenate([observations(a,sigma) for sigma in meta['sigmas'] for a in tracks])
    data = {'inputs':dict(geometry=geometry(g))}
    with np.load(OUT/'synthetic_ids.npz',allow_pickle=False) as f:
        for key in f.files:
            fold,method = key.split('_')
            data.setdefault(fold,{})[method] = f[key]
    for case in CASES:
        data[case] = dict(power_dbm=power(tracks,case,'cpu'))
    return meta,data


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pack',action='store_true',help='Export synthetic IDs after local inference')
    if parser.parse_args().pack:
        pack()
    torch.set_num_threads(4)
    main(reconstruct(),verify=True)
