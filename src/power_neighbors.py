"""Development-only empirical best-of-five power controls."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from src import trajectory_v1 as tr
from src.study_v2_common import load_val_context

c = tr.c
OUT = c.ROOT/'results/power_neighbors_v1'


def features(x,order):
    a = order[:,0].astype(float)*np.pi/128
    return np.column_stack((x[:,[0,8,9,12,13]],np.sin(a),np.cos(a)))


def greedy(cost):
    best = np.full(cost.shape[:2],30.,dtype='f')
    used = np.zeros((len(cost),256),bool)
    rows = np.arange(len(cost))
    ids = []
    for _ in range(5):
        score = np.minimum(best[:,:,None],cost).mean(1)
        score[used] = np.inf
        j = score.argmin(1)
        ids.append(j)
        used[rows,j] = True
        best = np.minimum(best,cost[rows,:,j])
    return np.column_stack(ids)


def exchange(cost,base):
    rows = np.arange(len(base))
    current = cost[rows[:,None],:,base].transpose(0,2,1)
    best = current.min(2).mean(1)
    result = base.copy()
    for k in range(5):
        retained = np.delete(current,k,axis=2).min(2)
        score = np.minimum(retained[:,:,None],cost).mean(1)
        score[rows[:,None],base] = np.inf
        j = score.argmin(1)
        v = score[rows,j]
        ok = v<best
        best[ok] = v[ok]
        result[ok] = base[ok]
        result[ok,k] = j[ok]
    return result


def fit_predict(s):
    train = [i for i in c.SCENARIOS if i!=s]
    xs,ps = [],[]
    for i in train:
        z,d,p = c.train(i)
        ix,a,t = tr.histories(*tr.raw(i),9)
        more,_ = tr.trajectory(a,t)
        x = np.column_stack((np.delete(z[ix],[0,2],axis=1),more))
        xs.append(x)
        ps.append(p[ix])
    # Fit circular offset on the three training shards.
    _,_,offset,_ = c.prepare(train)
    order = np.concatenate([c.ranking(c.train(i)[1][np.arange(len(c.train(i)[0]))%187>=8],offset) for i in train])
    x = features(np.concatenate(xs),order)
    p = np.concatenate(ps)
    cost = np.minimum(30,p.max(1,keepdims=True)-p).astype('f')
    scaler = StandardScaler().fit(x)
    search = NearestNeighbors(n_neighbors=128,algorithm='kd_tree').fit(scaler.transform(x))
    val = load_val_context(s)
    assert offset==val['config']['offset']
    ix = val['ix']
    neighbors = search.kneighbors(scaler.transform(features(val['x_long'],val['order'][ix])),return_distance=False)
    gps = val['gps_base'].astype(int)
    picks = {k:gps.copy() for k in ['gps','direct','exchange','constant']}
    picks['constant'][ix] = greedy(cost[None])
    for batch in np.array_split(np.arange(len(ix)),1+len(ix)//96):
        cc = cost[neighbors[batch]]
        picks['direct'][ix[batch]] = greedy(cc)
        picks['exchange'][ix[batch]] = exchange(cc,gps[ix[batch]])
    for ids in picks.values():
        assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    np.savez(OUT/f'choices{s}.npz',**picks)
    return val,picks


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    rows = []
    for s in c.SCENARIOS:
        val,picks = fit_predict(s)
        p = val['p']
        exc = p.max(1)-np.take_along_axis(p,val['order'],1).max(1)>3
        for seed in [218,42,7]:
            with np.load(c.ROOT/f'results/study_v3/f14_power_aware_f11/choices{s}_seed{seed}.npz') as f:
                picks[f'f14_{seed}'] = f['primary']
        for name,ids in picks.items():
            gap = p.max(1)-np.take_along_axis(p,ids,1).max(1)
            for b in np.unique(val['blocks']):
                m = val['blocks']==b
                for bucket,mask in [('all',m),('excluded',m&exc),('inside',m&~exc)]:
                    rows.append(dict(s=s,block=b,method=name.split('_')[0],bucket=bucket,n=mask.sum(),
                                     total=gap[mask].sum(dtype='d'),hit=(gap[mask]<=3).sum(),severe=(gap[mask]>10).sum()))
        print('Completed',s,flush=True)
    df = pd.DataFrame(rows).groupby(['s','block','method','bucket'],as_index=False).mean()
    df.to_csv(OUT/'blocks.csv',index=False)
    df = df[df.bucket=='all']
    rng = np.random.default_rng(218)
    rates,draws = [],[]
    for s,g in df.groupby('s'):
        a = g.groupby('method').sum(numeric_only=True)
        rates.append(pd.DataFrame(dict(s=s,apl=a.total/a.n,hit=100*a.hit/a.n,severe=100*a.severe/a.n)))
        totals = g.pivot(index='block',columns='method',values='total')
        n = g.groupby('block').n.first().to_numpy()
        j = rng.integers(len(n),size=(4000,len(n)))
        draws.append(totals.to_numpy()[j].sum(1)/n[j].sum(1)[:,None])
    rates = pd.concat(rates)
    rates.to_csv(OUT/'scenarios.csv')
    out = rates.groupby(level=0)[['apl','hit','severe']].mean()
    sample = np.mean(draws,0)
    out[['lo','hi']] = np.percentile(sample-sample[:,[out.index.get_loc('f14')]],[2.5,97.5],axis=0).T
    out.to_csv(OUT/'summary.csv')
    print(out)
