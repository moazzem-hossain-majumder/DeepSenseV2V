"""Single-thread post-warm-up online inference from available development histories."""
import gc
import json
import pickle
import time
import platform
import os

import joblib
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from src.review_replay import ROOT, OUT, LOCK, check
from src.locked_eval_v1 import compute_base_gps_inputs, tr, cv1
from src.study_v3_f11 import OUT as F11, predict_f11_components
from src.study_v3_f14_power import OUT as F14, predict_f14_components, decode_f14, features_b64


def trees(item):
    if isinstance(item, dict):
        for v in item.values():
            yield from trees(v)
    elif isinstance(item, (list, tuple)):
        for v in item:
            yield from trees(v)
    elif hasattr(item, 'estimators_'):
        for tree in item.estimators_:
            yield tree.tree_.node_count, tree.tree_.max_depth
    elif hasattr(item, '_predictors'):
        for row in item._predictors:
            for tree in row:
                yield len(tree.nodes), int(tree.nodes['depth'].max())


def bench(s):
    frozen = json.loads((LOCK/'freeze.json').read_text())['checkpoints']
    meta = json.loads((tr.PRIOR/f'fold{s}.json').read_text())
    base, offset = meta['base'], int(meta['offset'])
    path = cv1.DEST/f'val_{s}.npz'
    check(path, path.with_suffix('.sha256').read_text())
    with np.load(path) as f:
        g, t, rows = f['gps'], f['times'], f['rows']
    ix, a, times = tr.histories(g, t, rows, 9)
    with np.load(F14/f'choices{s}_seed218.npz') as f:
        expected = f['primary'][ix]
    anchors = json.loads((F11/f'fold{s}.json').read_text())['anchors']
    spec = json.loads((F14/f'fold{s}.json').read_text())
    cfg = spec['config']
    params = (spec['representative'], cfg['w_db'], cfg['lam'], cfg['gate_kind'], cfg['gate_thr'], cfg['tau'])
    models = []
    for name, directory, suffix in [('trajectory_v1',tr.OUT,'_9'), ('f11',F11,''), ('f14',F14,'')]:
        weights = directory/f'fold{s}{suffix}.joblib'
        check(weights, frozen[f'{name}_fold{s}'])
        blob = joblib.load(weights)
        models.append(blob['shift'] if suffix else blob['seed_models'][218])
        del blob
    shift, binary, power = models
    for mod in models:
        for v in (mod.values() if isinstance(mod, dict) else [mod]):
            if hasattr(v, 'n_jobs'):
                v.n_jobs = 1

    def run(j, full):
        _, _, _, short, order, ids = compute_base_gps_inputs(g[ix[j]], t[ix[j]], offset, base)
        more, delta = tr.trajectory(a[j], times[j])
        x = np.column_stack((short, more)).astype('f')
        choices = tr.menu(order, base, delta)
        k = cv1.choose(shift.predict(x), meta['matched_threshold'])
        gps = choices[np.arange(len(j)), k]
        if not full:
            return gps
        v = features_b64(x, ids, gps)
        return decode_f14(predict_f11_components(binary,v), predict_f14_components(power,v),
                          params, ids, gps, anchors)

    positions = np.linspace(0,len(ix)-1,55,dtype=int)
    for full in (False, True):
        objects = models if full else [shift]
        size = len(pickle.dumps(objects, protocol=5))/2**20
        nodes, depth = np.array(list(trees(objects))).T
        gc.collect()
        times_ms = []
        for i in positions:
            j = np.array([i])
            start = time.perf_counter_ns()
            result = run(j, full)
            times_ms.append((time.perf_counter_ns()-start)/1e6)
            if full:
                np.testing.assert_array_equal(result, expected[j])
        if full:
            for j in np.array_split(np.arange(len(ix)), 1+len(ix)//512):
                np.testing.assert_array_equal(run(j, True), expected[j])
        mem = psutil.Process().memory_info()
        yield dict(s=s, method='f14' if full else 'gps', trees=len(nodes), nodes=nodes.sum(),
                   max_depth=depth.max(), path_upper_bound=depth.sum(), model_mib=size,
                   process_rss_mib=mem.rss/2**20, process_peak_mib=getattr(mem,'peak_wset',0)/2**20,
                   median_ms=np.median(times_ms[5:]), p95_ms=np.percentile(times_ms[5:],95),
                   checked=len(ix) if full else 0, cpu=os.getenv('PROCESSOR_IDENTIFIER',platform.processor()))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        measurements = pd.DataFrame(row for s in range(36,40) for row in bench(s))
    print(measurements.to_string(index=False))
    measurements.to_csv(OUT/'timing.csv', index=False)
