"""Post-hoc check: is the contamination threshold alone sufficient?"""
import json
import numpy as np
from src.robust_swap_v1 import OUT, SEEDS, F14, c, library, query


def main():
    for s in c.SCENARIOS:
        offset,scaler,search,cost = library(s)
        ix,x = query(s,offset)
        nbr = search.kneighbors(scaler.transform(x),return_distance=False)
        base = np.stack([np.load(F14/f'choices{s}_seed{seed}.npz')['primary'] for seed in SEEDS])
        with np.load(OUT/f'choices{s}.npz') as f:
            free,veto,robust = [f[k] for k in ('capped','veto','robust')]
        arm = base.copy()
        for j in np.array_split(np.arange(len(ix)),128):
            local = cost[nbr[j]]
            def risk(picks):
                ids = picks[:,ix[j]]
                values = np.take_along_axis(local[None],ids[:,:,None,:],axis=-1).min(-1)
                return np.minimum(values,15).mean(-1,dtype=float)
            old = risk(base)
            for candidate in (veto,free):
                accept = .98*(old-risk(candidate))>.02*15
                choices = np.where(accept[:,:,None],candidate[:,ix[j]],base[:,ix[j]])
                if candidate is veto:
                    np.testing.assert_array_equal(choices,robust[:,ix[j]])
                else:
                    arm[:,ix[j]] = choices
        path = OUT/f'guard{s}.npz'
        np.savez(path,picks=arm)
        path.with_suffix('.json').write_text(json.dumps(dict(sha256=c.digest(path),
            source=c.digest(c.ROOT/'src/guard_ablation.py'))))
        print(s,(arm!=robust).any(2).sum())


if __name__=='__main__':
    main()
