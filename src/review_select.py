"""Full-codebook development comparators. No validation power access."""
from pathlib import Path
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from src.constrained_power import library, query, c, SEEDS
from src.power_neighbors import tr, features
from src.review_replay import OUT

CACHE = c.ROOT/'data/processed/review_v2'


def greedy(cost, w):
    # U = (1-w) hit + w (15-gap)_+/15. Arbitrary positive scaling is harmless.
    u = (1-w)*15*(cost <= 3) + w*np.maximum(15-cost, 0)
    best = np.zeros(cost.shape[:2], dtype=np.float32)
    used = np.zeros((len(cost), cost.shape[-1]), bool)
    rows = np.arange(len(cost))
    ids = []
    for _ in range(5):
        score = np.maximum(u, best[:, :, None]).sum(1, dtype=float)
        score[used] = -np.inf
        j = score.argmax(1)
        ids.append(j)
        used[rows, j] = True
        best = np.maximum(best, u[rows, :, j])
    return np.column_stack(ids)


def leaf_sample(x, cost, q, seed):
    forest = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=64,
                                 max_features=.75, random_state=seed, n_jobs=3)
    forest.fit(x, np.minimum(cost, 15))
    train, test = forest.apply(x), forest.apply(q)
    rng = np.random.default_rng(seed)
    out = []
    for a, b in zip(train.T, test.T):
        order = a.argsort(kind='stable')
        left = np.searchsorted(a[order], b)
        right = np.searchsorted(a[order], b, side='right')
        assert (left < right).all()
        out.extend(order[rng.integers(left, right)] for _ in range(2))
    return np.column_stack(out)


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for s in c.SCENARIOS:
        off, scaler, search, cost = library(s)
        ix, x = query(s, off)
        q = scaler.transform(x)
        with np.load(tr.OUT/f'choices{s}.npz') as f:
            base = f['shift_9']
        train = []
        for i in c.SCENARIOS:
            if i == s:
                continue
            z, d, _ = c.train(i)
            pos, g, t = tr.histories(*tr.raw(i), 9)
            a = np.column_stack((np.delete(z[pos], [0, 2], axis=1), tr.trajectory(g,t)[0]))
            train.append(features(a, c.ranking(d[pos], off)))
        fit = scaler.transform(np.concatenate(train))
        assert len(fit) == len(cost)
        for seed in (0, *SEEDS):
            nbr = (leaf_sample(fit, cost, q, seed) if seed else
                   search.kneighbors(q, return_distance=False))
            assert nbr.shape == (len(ix),128)
            result = {}
            for key, w in [('hit',0.), ('mix',.5), ('power',1.)]:
                ids = base.copy()
                for j in np.array_split(np.arange(len(ix)), 1+len(ix)//96):
                    ids[ix[j]] = greedy(cost[nbr[j]], w)
                result[key] = ids
            path = CACHE/f'sets_{s}_{seed}.npz'
            np.savez(path, **result)
            (OUT/f'sets_{s}_{seed}.json').write_text(json.dumps(dict(
                source=c.digest(Path(__file__)), sha256=c.digest(path)), indent=2))
            print(s, seed, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
