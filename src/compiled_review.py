"""Pack the numerical sklearn trees for single-forecast inference. No refitting."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits

from src.review_timing import (F11,F14,tr,cv1,compute_base_gps_inputs,features_b64,
                               predict_f11_components,predict_f14_components,decode_f14)
from src.gps_provenance import OUT
from src.posthoc_v3 import read, MANIFEST, check


@njit
def evaluate(x,nodes,values,start,widths,cols,bias):
    result = bias.copy()
    for k in range(len(start)):
        j = start[k]
        while nodes[j,0]>=0:
            feature = int(nodes[j,0])
            j = int(nodes[j,2] if x[feature]<=nodes[j,1] else nodes[j,3])
        v = int(nodes[j,4])
        for i in range(widths[k]):
            result[cols[k]+i] += values[v+i]
    return result


def pack(models):
    nodes,values,start,widths,cols,bias = [],[],[],[],[],[]
    row = ptr = 0
    for model in models:
        col = len(bias)
        forest = hasattr(model,'estimators_')
        if forest:
            estimators = model.estimators_
            bias.extend([0.]*model.n_outputs_)
        else:
            estimators = [a[0] for a in model._predictors]
            bias.append(model._baseline_prediction.item())
        for est in estimators:
            if forest:
                t = est.tree_
                feature,cut,left,right = t.feature,t.threshold,t.children_left,t.children_right
                weight = t.value[:,:,0]/len(estimators)
            else:
                t = est.nodes
                assert not t['is_categorical'].any()
                feature = np.where(t['is_leaf']>0,-1,t['feature_idx'])
                cut,left,right = t['num_threshold'],t['left'],t['right']
                weight = t['value'][:,None]
            width = weight.shape[1]
            start.append(row)
            widths.append(width)
            cols.append(col)
            nodes.append(np.column_stack((feature,cut,left+row,right+row,ptr+np.arange(len(weight))*width)))
            values.append(weight.ravel())
            ptr += weight.size
            row += len(weight)
    return np.vstack(nodes),np.concatenate(values),np.array(start),np.array(widths),np.array(cols),np.array(bias)


def families(binary,power):
    return pack([m for a,risk in [(binary,'et_excl'),(power,'et_k64_db')]
                 for m in [*a['hgb_loss'],*a['hgb_resc'],a['et_loss'],a['et_resc'],a[risk]]])


def unpack(values):
    b,d = np.split(values.astype('f')[None],2,axis=1)
    keys = ('hl','hr','el','er','ex')
    def pieces(x):
        parts = np.split(x,[5,50,55,100],axis=1)
        assert parts[-1].shape==(1,1)
        parts[-1] = parts[-1].ravel()
        return parts
    return dict(zip(keys,pieces(b))),dict(zip(('hl_db','hr_db','el_db','er_db','k64_db'),pieces(d)))


def bench(s):
    meta = read(tr.PRIOR/f'fold{s}.json')
    shift = joblib.load(tr.OUT/f'fold{s}_9.joblib')['shift']
    shift.n_jobs = 1
    a,b = [joblib.load(folder/f'fold{s}.joblib')['seed_models'][218] for folder in (F11,F14)]
    for mod in (a,b):
        for model in mod.values():
            if hasattr(model,'n_jobs'):
                model.n_jobs=1
    spec = read(F14/f'fold{s}.json')
    cfg = spec['config']
    params = (spec['representative'],cfg['w_db'],cfg['lam'],cfg['gate_kind'],cfg['gate_thr'],cfg['tau'])
    anchors = read(F11/f'fold{s}.json')['anchors']
    with np.load(cv1.DEST/f'val_{s}.npz') as f:
        g,t,rows = f['gps'],f['times'],f['rows']
    ix,history,ht = tr.histories(g,t,rows,9)
    expected = np.load(F14/f'choices{s}_seed218.npz')['primary'][ix]
    gps_expected = np.load(tr.OUT/f'choices{s}.npz')['shift_9'][ix]
    gps,models = pack([shift]),families(a,b)

    def run(j,fast):
        _,_,_,short,order,ids = compute_base_gps_inputs(g[ix[j]],t[ix[j]],meta['offset'],meta['base'])
        more,delta = tr.trajectory(history[j],ht[j])
        x = np.column_stack((short,more)).astype('f')
        opts = tr.menu(order,meta['base'],delta)
        if fast:
            scores = np.stack([evaluate(v,*gps) for v in x])
        else:
            scores = shift.predict(x)
        base = opts[np.arange(len(x)),cv1.choose(scores,meta['matched_threshold'])]
        v = features_b64(x,ids,base)
        if fast:
            raw = np.stack([evaluate(row,*models) for row in v])
            bin_pred,db_pred = unpack(raw[0]) if len(x)==1 else batch_unpack(raw)
        else:
            bin_pred,db_pred = predict_f11_components(a,v),predict_f14_components(b,v)
        return base,decode_f14(bin_pred,db_pred,params,ids,base,anchors)

    def batch_unpack(raw):
        items = [unpack(row) for row in raw]
        return [{k:np.concatenate([a[i][k] for a in items]) for k in items[0][i]} for i in (0,1)]

    for j in np.array_split(np.arange(len(ix)),12):
        base,actual = run(j,True)
        np.testing.assert_array_equal(base,gps_expected[j])
        np.testing.assert_array_equal(actual,expected[j])
    durations = [[],[]]
    for i,k in enumerate(np.linspace(0,len(ix)-1,55,dtype=int)):
        j = np.array([k])
        for fast in [i%2,1-i%2]:
            stamp = time.perf_counter_ns()
            base,actual = run(j,fast)
            elapsed = (time.perf_counter_ns()-stamp)/1e6
            np.testing.assert_array_equal(actual,expected[j])
            if i>=5:
                durations[fast].append(elapsed)
    return dict(s=s,n=len(ix),packed_mib=sum(v.nbytes for v in (*gps,*models))/2**20,
                native_ms=np.median(durations[0]),compiled_ms=np.median(durations[1]),
                native_p95=np.percentile(durations[0],95),compiled_p95=np.percentile(durations[1],95))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        results=[]
        for s in range(36,40):
            for kind,file in [('f11',F11/f'fold{s}.joblib'),('f14',F14/f'fold{s}.joblib'),
                              ('trajectory_v1',tr.OUT/f'fold{s}_9.joblib')]:
                check(file,MANIFEST['checkpoints'][f'{kind}_fold{s}'])
            results.append(bench(s))
            print(results[-1],flush=True)
        pd.DataFrame(results).to_csv(OUT/'compiled.csv',index=False)
