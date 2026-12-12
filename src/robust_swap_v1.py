"""One-exchange policy with individual threshold vetoes and contamination bound."""
from pathlib import Path
import json
import numpy as np
from src.constrained_power import F14, SEEDS, library, query, c

OUT = c.ROOT/'results/robust_swap_v1'
ARMS = ('capped','veto','robust')


def optimize(cost,base):
    rows = np.arange(len(base))
    current = cost[rows[:,None],:,base].transpose(0,2,1)
    old = current.min(2)
    best = {k:np.zeros(len(base)) for k in ARMS}
    result = {k:base.copy() for k in ARMS}
    for slot in range(5):
        keep = np.delete(current,slot,axis=2).min(2)
        gap = np.minimum(keep[:,:,None],cost)
        gain = (np.minimum(old,15)[:,:,None]-np.minimum(gap,15)).mean(1,dtype=float)
        gain[rows[:,None],base] = -np.inf
        veto = (((gap>3)&(old[:,:,None]<=3))|((gap>10)&(old[:,:,None]<=10))).any(1)
        safe = np.where(veto,-np.inf,gain)
        for k,score in zip(ARMS,(gain,safe,.98*safe-.02*15)):
            j = score.argmax(1)
            val = score[rows,j]
            improve = val>best[k]
            result[k][improve] = base[improve]
            result[k][improve,slot] = j[improve]
            best[k][improve] = val[improve]
    return result


def main():
    OUT.mkdir(exist_ok=True)
    files = [c.ROOT/'src/constrained_power.py',Path(__file__),c.ROOT/'paper/ROBUST_SWAP_V1.md',c.ROOT/'src/power_neighbors.py',
             *[F14/f'choices{s}_seed{seed}.npz' for s in c.SCENARIOS for seed in SEEDS],
             *sorted(c.DEST.glob('*.sha256'))]
    hashes = {p.relative_to(c.ROOT).as_posix():c.digest(p) for p in files}
    for s in c.SCENARIOS:
        path = OUT/f'choices{s}.npz'
        if path.exists() and path.with_suffix('.json').exists():
            assert json.loads(path.with_suffix('.json').read_text())==dict(files=hashes,sha256=c.digest(path))
            continue
        offset,scaler,search,cost = library(s)
        ix,x = query(s,offset)
        nbr = search.kneighbors(scaler.transform(x),return_distance=False)
        base = np.stack([np.load(F14/f'choices{s}_seed{seed}.npz')['primary'] for seed in SEEDS])
        picks = {k:base.copy() for k in ARMS}
        # Collapse identical seed decisions on the same history.
        unique,inv = np.unique(np.column_stack((np.tile(np.arange(len(ix)),3),base[:,ix].reshape(-1,5))),
                               axis=0,return_inverse=True)
        output = {k:[] for k in ARMS}
        for batch in np.array_split(unique,1+len(unique)//96):
            for k,v in optimize(cost[nbr[batch[:,0]]],batch[:,1:]).items():
                output[k].append(v)
        for k in ARMS:
            picks[k][:,ix] = np.concatenate(output[k])[inv.ravel()].reshape(3,len(ix),5)
        np.savez(path,**picks)
        path.with_suffix('.json').write_text(json.dumps(dict(files=hashes,sha256=c.digest(path)),indent=2))
        print('Frozen',s,len(unique),flush=True)


if __name__=='__main__':
    main()
