"""Retrospective replay of existing decisions only. No model fitting or selection."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/review_v2'
LOCK = ROOT/'results/locked_eval_v1'
F14 = 'f14_power_aware_f11'
SEEDS = (218, 42, 7)


def check(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path


def interval(df, cols):
    """One draw has the observed number of whole blocks in each scenario."""
    rng = np.random.default_rng(218)
    draws, means = [], []
    for _, g in df.groupby('s'):
        g = g.sort_values('block')
        n, x = g.n.to_numpy(), g[cols].to_numpy()
        j = rng.integers(len(g), size=(4000, len(g)))
        draws.append((n[j, None]*x[j]).sum(1)/n[j].sum(1)[:, None])
        means.append(np.average(x, axis=0, weights=n))
    return pd.DataFrame([np.mean(means, axis=0), *np.percentile(np.mean(draws, axis=0),
                        [2.5, 97.5], axis=0)], columns=cols, index=['mean', 'low', 'high'])


def deficit(p, ids):
    assert ids.shape == (len(p), 5) and ids.min() >= 0 and ids.max() < 256
    assert (np.diff(np.sort(ids.astype(int))) > 0).all()
    return p.max(1) - np.take_along_axis(p, ids, 1).max(1)


def replay():
    from src.conservative_geometry import observed_geometry, wrap
    manifest = json.loads((LOCK/'freeze.json').read_text())
    rows = []
    for split in ('calib', 'test'):
        # Git may translate line endings for text artifacts, compare numerical values below.
        expected = pd.read_csv(LOCK/f'{split}_scenarios.csv')
        for s in range(36, 40):
            path = ROOT/f'data/processed/locked_eval_v1/{split}_{s}.npz'
            picks = LOCK/f'choices_{split}_{s}.npz'
            check(path, manifest['shards'][f'{split}_{s}'])
            check(picks, manifest['choices_hashes'][split][str(s)])
            with np.load(path) as f, np.load(picks) as pred:
                g, t, p, b = f['gps'], f['times'], f['profiles'], f['blocks']
                gps, fixed = pred['gps_shift9'], pred['const_rescue_1']
                models = [pred[f'{F14}_seed{seed}'] for seed in SEEDS]
            offset = json.loads((ROOT/f'results/context_ablation_v1/fold{s}.json').read_text())['offset']
            ctrl = json.loads((ROOT/f'results/controls_v1/fold{s}.json').read_text())['const_rescue_1']
            a = observed_geometry(g[:, :, :2], g[:, :, 3:5], t)[0].astype('f')
            d = np.abs(wrap(a[:, None]-np.linspace(-np.pi, np.pi, 256))).astype('f')
            # Independently sort increasing clipped distance, preserving index ties.
            cost = np.minimum(.5*(np.roll(d, offset, axis=1)/.35)**2, 20.)
            pool = np.argsort(cost, kind='stable')[:, :64]
            assert (gps[:, :, None] == pool[:, None, :]).any(2).all()
            oracle = p.max(1)-np.take_along_axis(p, pool, 1).max(1) <= 3
            base, const = deficit(p, gps), deficit(p, fixed)
            gaps = np.stack([deficit(p, ids) for ids in models])
            changed = np.any(gps != fixed, axis=1)
            assert (fixed[changed, ctrl['slot']] == ctrl['beam']).all()
            for k, seed in enumerate(SEEDS):
                ref = expected.query('scenario == @s and method == @F14 and seed == @seed').iloc[0]
                assert (~oracle).sum() == ref.excluded
                np.testing.assert_allclose([100*(gaps[k]<=3).mean(), gaps[k].mean(dtype=float)],
                                           [ref.hit_3db, ref.apl_db], atol=1e-6)
            hit = (gaps<=3).mean(0)
            for block in np.unique(b):
                m = b == block
                rows.append(dict(split=split, s=s, block=block, n=int(m.sum()), beam=ctrl['beam'],
                    slot=ctrl['slot'], swaps=changed[m].sum(), excluded=(~oracle[m]).sum(),
                    fixed_rescue=((const[m]<=3)&~oracle[m]).sum(),
                    fixed_damage=((const[m]>3)&(base[m]<=3)).sum(),
                    f14_rescue=hit[m & ~oracle].sum(), f14_damage=(1-hit[m & (base<=3)]).sum(),
                    f14_inside_gain=hit[m & oracle & (base>3)].sum(),
                    gps=100*(base[m]<=3).mean(), fixed=100*(const[m]<=3).mean(),
                    ceiling=100*oracle[m].mean(), f14=100*hit[m].mean(),
                    gps_db=base[m].mean(dtype=float), fixed_db=const[m].mean(dtype=float),
                    f14_db=gaps[:, m].mean(dtype=float)))
    return pd.DataFrame(rows)


def summarize(df):
    tables = []
    for split, g in df.groupby('split'):
        g = g.copy()
        for method, key in [('gps','gps_shift9'), ('fixed','const_rescue_1'), ('f14', F14)]:
            tag = 'locked_test' if split == 'test' else split
            ref = pd.read_csv(ROOT/f'results/final_audit/per_block_{tag}.csv').query('method == @key')
            ref = ref.rename(columns={'n_windows':'n','hit_3db_mean':'hit_3db','apl_db_mean':'apl_db'})
            both = g.merge(ref, left_on=['s','block','n'], right_on=['scenario','block','n'],
                           validate='one_to_one')
            assert len(both) == len(g) == len(ref)
            np.testing.assert_allclose(both[[method, method+'_db']], both[['hit_3db','apl_db']], atol=2e-6)
        for name in ['gps','fixed','ceiling','fixed_db','gps_db']:
            g['vs_'+name] = g['f14_db' if name.endswith('_db') else 'f14']-g[name]
        table = interval(g, ['f14','ceiling','vs_ceiling','vs_gps','vs_fixed','vs_fixed_db','vs_gps_db'])
        tables.append(table.assign(split=split))
    return pd.concat(tables)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    df = replay()
    summary = summarize(df)
    print(summary.round(5).to_string())
    df.to_csv(OUT/'replay.csv', index=False)
    summary.to_csv(OUT/'replay_intervals.csv', index_label='stat')
