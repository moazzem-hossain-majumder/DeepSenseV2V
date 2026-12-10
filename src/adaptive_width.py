"""Fit deterministic five-rank policies exclusively from development training shards."""
import json
from pathlib import Path
import numpy as np
from src.dev_controls import SCENARIOS, optimal, shard
from src.dev_export import ROOT, DEST, digest

OUT = ROOT/'results/adaptive_width_v1'
WIDTHS = (20,32,48,64)


def ranking(d,offset):
    scores = np.maximum(-.5*(np.roll(d,offset,axis=1)/.35)**2,-20)
    return np.argsort(-scores,axis=1,kind='stable')[:,:64]


def signals(x):
    return dict(speed=x[:,4],distance=np.hypot(x[:,14],.85*x[:,15])*111195)


def improve(bits,start):
    ids = tuple(sorted(start))
    def count(action):
        a,b,c,d,e = action
        return (bits[a]|bits[b]|bits[c]|bits[d]|bits[e]).bit_count()
    while True:
        best,score = ids,count(ids)
        for i in range(5):
            rest = ids[:i]+ids[i+1:]
            for j in range(len(bits)):
                if j in ids:
                    continue
                trial = tuple(sorted(rest+(j,)))
                hits = count(trial)
                if hits>score:
                    best,score = trial,hits
        if best==ids:
            return score,ids
        ids = best


def search(mask,base):
    bits = [int.from_bytes(np.packbits(col).tobytes(),'big') for col in mask.T]
    result = {}
    current = tuple(map(int,base))
    for k in WIDTHS:
        union = 0
        greedy = []
        for _ in range(5):
            j = max((j for j in range(k) if j not in greedy),
                    key=lambda j:(union|bits[j]).bit_count())
            greedy.append(j)
            union |= bits[j]
        score,current = max((improve(bits[:k],a) for a in (current,greedy)),key=lambda pair:pair[0])
        result[str(k)] = dict(ranks=list(current),hits=score,
                              width=next(w for w in WIDTHS if max(current)<w))
    return result


def fit(s):
    assert s in SCENARIOS
    train = [i for i in SCENARIOS if i!=s]
    x,d,p,_ = [np.concatenate(z) for z in zip(*(shard(i,'train') for i in train))]
    offset = int(np.take_along_axis(p,(d.argmin(1)[:,None]+np.arange(256))%256,1).mean(0).argmax())
    useful = np.take_along_axis(p,ranking(d,offset),1)-p.max(1,keepdims=True)>=-3
    base = optimal(useful[:,:20])
    pooled = search(useful,base)
    assert pooled['20']['ranks']==base.tolist()
    gates = {}
    for name,v in signals(x).items():
        cuts = np.quantile(v,[1/3,2/3])
        bins = np.searchsorted(cuts,v,side='right')
        groups = []
        for j in range(3):
            group = useful[bins==j]
            if len(group)<500:
                rule = dict(width=20,ranks=base.tolist(),hits=int(group[:,base].any(1).sum()))
                policies = {str(k):rule for k in WIDTHS}
            else:
                policies = search(group,base)
            groups.append(dict(n=len(group),policies=policies))
        gates[name] = dict(cuts=cuts.tolist(),groups=groups)
    return dict(training=train,n=len(x),offset=offset,pooled=pooled,gates=gates)


def actions(x,fold):
    for k,policy in fold['pooled'].items():
        yield 'pooled'+k,np.tile(policy['ranks'],(len(x),1))
    for name,v in signals(x).items():
        gate = fold['gates'][name]
        bins = np.searchsorted(gate['cuts'],v,side='right')
        for k in ('20','64'):
            table = np.array([g['policies'][k]['ranks'] for g in gate['groups']])
            yield name+('_adaptive' if k=='64' else '_20'),table[bins]


def sources():
    paths = [Path(__file__).resolve(),ROOT/'paper/ADAPTIVE_WIDTH_V1.md',
             ROOT/'src/dev_controls.py',ROOT/'src/dev_export.py',ROOT/'src/conservative_geometry.py',
             *(DEST/f'train_{s}.sha256' for s in SCENARIOS)]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    files = sources()
    for s in SCENARIOS:
        path = OUT/f'fold{s}.json'
        if path.exists():
            assert json.loads(path.read_text())['sources']==files
        else:
            fold = fit(s)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(sources=files,fold=fold),indent=2))
            tmp.replace(path)
        print('Frozen',s,flush=True)
    (OUT/'freeze.json').write_text(json.dumps({str(s):digest(OUT/f'fold{s}.json') for s in SCENARIOS},indent=2))
