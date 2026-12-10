"""Independent exhaustive selection via Python integer bitsets, plus paired audit."""
import json
from itertools import combinations
import pandas as pd
import numpy as np
from src.dev_controls import training, validation, SCENARIOS, SPREAD
from src.controlled_v1 import OUT
from src.dev_export import DEST, digest


def brute(mask):
    bits = [int.from_bytes(np.packbits(v).tobytes(),'big') for v in mask.T]
    def count(ids):
        a,b,c,d,e = ids
        return (bits[a]|bits[b]|bits[c]|bits[d]|bits[e]).bit_count()
    return list(max(combinations(range(len(bits)),5),key=count))


def main():
    report = json.loads((OUT/'evaluation.json').read_text())
    assert len(report['checkpoints'])==144
    assert all(digest(OUT/k)==v for k,v in report['checkpoints'].items())
    data = []
    for s in SCENARIOS:
        with np.load(DEST/f'train_{s}.npz') as a, np.load(DEST/f'val_{s}.npz') as b:
            assert a['targets'].max()<b['rows'].min()
            assert set(a['image_ids']).isdisjoint(b['image_ids'])
            assert set(a['blocks']).isdisjoint(b['blocks'])
        _,g,o = training(s)
        ids = brute(g>=-3)
        assert ids==report['folds'][str(s)]['fixed']
        _,gap,blocks = validation(s,o)
        base = (gap[:,SPREAD]>=-3).any(1)
        new = (gap[:,ids]>=-3).any(1)
        for b in np.unique(blocks):
            m = blocks==b
            data.append(dict(scenario=s,block=b,n=m.sum(),base=base[m].sum(),fixed=new[m].sum(),
                             gains=(m&new&~base).sum(),losses=(m&base&~new).sum()))
        print(s,ids)
    df = pd.DataFrame(data)
    sums = df.groupby('scenario').sum()
    scores = pd.read_csv(OUT/'summary.csv',index_col=0)
    for name,col in [('spread','base'),('fixed','fixed')]:
        np.testing.assert_allclose(100*sums[col]/sums.n,scores.loc[name,list(map(str,SCENARIOS))])
    print(df.to_string(index=False))
    df.to_csv(OUT/'paired_audit.csv',index=False)


if __name__=='__main__':
    main()
