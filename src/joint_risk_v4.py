"""Training-only local exchange search with matched nominal and delayed fits."""
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from src.constrained_power import tr, c, features, F14, SEEDS
from src.gps_provenance import seconds
from src.review_replay import ROOT, check

OUT = ROOT/'results/joint_v4'
CACHE = ROOT/'data/processed/joint_v4'
BUDGETS = (0,1,3,6,12)


def histories(s, split):
    assert split in ('train','val')
    path = c.DEST/f'{split}_{s}.npz'
    check(path,path.with_suffix('.sha256').read_text().strip())
    df = pd.read_csv(ROOT/f'data/raw/scenario{s}/scenario{s}.csv')
    idx = pd.Index(df.abs_index)
    with np.load(path) as f:
        g,t,rows = f['gps'],f['times'],f['rows']
        y = idx.get_indexer(f['targets'])
        b = f['blocks']
        p = f['profiles'] if split=='train' else None
    assert y.min()>=0
    ix,a,t9 = tr.histories(g,t,rows,9)
    mask = ix%187>=27
    target = ix[mask]
    earlier = target-19
    assert np.array_equal(b[target],b[earlier])
    stamps = np.maximum(*[seconds(df[f'unit{u}_gps1']) for u in (1,2)])
    end = np.minimum.reduce([seconds(df.timestamp)]+[seconds(df[f'unit1_pwr{u}']) for u in range(1,5)])
    z,d = geometry(g,t)
    x = np.column_stack((np.delete(z[ix],[0,2],axis=1),tr.trajectory(a,t9)[0])).astype('f')
    shift = tr.trajectory(a,t9)[1]
    arms = {}
    for lag,j in [(0,target),(19,earlier)]:
        loc = np.searchsorted(ix,j)
        assert np.array_equal(ix[loc],j)
        ids = idx.get_indexer((rows[j,-1,None]-np.arange(16,-1,-2)).ravel()).reshape(-1,9)
        assert ids.min()>=0
        assert (df.seq_index.to_numpy()[ids]==df.seq_index.to_numpy()[y[target],None]).all()
        np.testing.assert_allclose(a[loc],df[[f'unit{u}_gps1_{k}' for u in (1,2)
                                    for k in ('lat','lon','hdop')]].to_numpy()[ids],rtol=0,atol=1e-8)
        margin = end[y[target]]-.5-stamps[ids].max(1)
        if lag:
            assert (margin>=1).all()
        arms[lag] = (x[loc],d[j],shift[loc],float(margin.min()))
    return arms, target, None if p is None else p[target], b[target]


def geometry(g,t):
    from src.conservative_geometry import observed_geometry,wrap
    a,b,ctx = observed_geometry(g[:,:,:2],g[:,:,3:5],t)
    dist = np.abs(wrap(a.astype('f')[:,None]-np.linspace(-np.pi,np.pi,256))).astype('f')
    v = np.column_stack((ctx,np.sin(a),np.cos(a),np.sin(b),np.cos(b))).astype('f')
    return c.context(g,t,v,dist),dist


def fit(train,lag):
    x,d,shift = [np.concatenate([v[0][lag][k] for v in train]) for k in range(3)]
    p = np.concatenate([v[2] for v in train])
    offset = int(np.take_along_axis(p,(d.argmin(1)[:,None]+np.arange(256))%256,1).mean(0).argmax())
    order = c.ranking(d,offset)
    cost = p.max(1,keepdims=True)-p
    ranks = c.optimal(np.take_along_axis(cost,order[:,:20],1)<=3)
    options = tr.menu(order,ranks,shift)
    model = c.model(x,c.outcomes(p,options),500)
    lib = features(x,order)
    scale = StandardScaler().fit(lib)
    nn = NearestNeighbors(n_neighbors=128,algorithm='kd_tree').fit(scale.transform(lib))

    def predict(data):
        a,d,m,_ = data
        order = c.ranking(d,offset)
        j = c.choose(model.predict(a),0.)
        base = tr.menu(order,ranks,m)[np.arange(len(a)),j]
        nbr = nn.kneighbors(scale.transform(features(a,order)),return_distance=False)
        return base,nbr
    return predict,cost,dict(offset=offset,ranks=ranks.tolist(),train=len(cost))


def actions():
    rows = [list(range(5))]
    for size in (1,2):
        for drop in combinations(range(5),size):
            for add in combinations(range(5,15),size):
                row = list(range(5))
                for i,j in zip(drop,add):
                    row[i] = j
                rows.append(row)
    return np.array(rows)


def menu(cost,base):
    by_power = -np.minimum(cost,15).mean(1,dtype=float)
    by_hit = (cost<=3).sum(1).astype(float)
    r = np.arange(len(base))
    for v in (by_power,by_hit):
        v[r[:,None],base] = -np.inf
    extra = []
    for i in range(10):
        j = (by_power if i%2==0 else by_hit).argmax(1)
        extra.append(j)
        by_power[r,j] = by_hit[r,j] = -np.inf
    return np.column_stack((base,*extra))


def stats(x):
    return torch.stack((x.mean(2),(x>3).sum(2),(x>10).sum(2)),2)


def estimates(cost,act):
    # B x 15 x 128. Score the resulting set and independently price removals.
    old = cost[:,:5]
    base = stats(old.amin(1,keepdim=True))
    losses = torch.cat([stats(old[:,[k for k in range(5) if k!=j]].amin(1,keepdim=True))-base
                        for j in range(5)],1)
    # Unchanged slots in the proposal are already included in old.
    selected = cost[:,act[:,0]]
    for j in range(1,5):
        selected = torch.minimum(selected,cost[:,act[:,j]])
    union = stats(torch.minimum(selected,old.amin(1,keepdim=True)))
    separate = union+(act>=5).to(cost.dtype)@losses
    return stats(selected),separate


def select(est,limit):
    loss,miss,severe = est.unbind(2)
    if limit=='max':
        ok = miss==miss.amin(1,keepdim=True)
    elif limit=='free':
        ok = torch.ones_like(loss,dtype=torch.bool)
    else:
        ok = (miss<=miss[:,:1]+limit)&(severe<=severe[:,:1])
    return loss.masked_fill(~ok,torch.inf).argmin(1)


def exchange(cost,nbr,base,device='cuda'):
    act = torch.tensor(actions(),device=device)
    result = {}
    for ix in np.array_split(np.arange(len(base)),1+len(base)//96):
        mat = cost[nbr[ix]]
        ids = menu(mat,base[ix])
        local = np.take_along_axis(mat,ids[:,None,:],2).transpose(0,2,1)
        true,proxy = estimates(torch.as_tensor(local,device=device,dtype=torch.float64),act)
        picks,names = [],[]
        for family,est in [('joint',true),('single',true[:,:51]),('factor',proxy)]:
            for limit in (*BUDGETS,'free','max'):
                names.append(f'{family}_{limit}')
                picks.append(select(est,limit))
        j = torch.stack(picks,1)
        row = torch.arange(len(ix),device=device)[:,None]
        deltas = (true[row,j]-true[:,:1]).cpu().numpy()
        slots = act[j].cpu().numpy()
        for k,name in enumerate(names):
            chosen = np.take_along_axis(ids,slots[:,k],1)
            result.setdefault(name,[]).append(np.column_stack((chosen,deltas[:,k])))
    return {k:np.concatenate(v) for k,v in result.items()}


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    source = c.digest(Path(__file__))
    train = {s:histories(s,'train') for s in c.SCENARIOS}
    for s in c.SCENARIOS:
        data,target,_,blocks = histories(s,'val')
        sources = [train[i] for i in c.SCENARIOS if i!=s]
        for lag in (0,19):
            file = CACHE/f'fold{s}_{lag}.npz'
            record = OUT/f'fold{s}_{lag}.json'
            if record.exists():
                info = json.loads(record.read_text())
                assert info['source']==source and c.digest(file)==info['sha256']
                continue
            predict,cost,info = fit(sources,lag)
            base,nbr = predict(data[lag])
            choices = exchange(cost,nbr,base)
            choices['base'] = base
            choices['nominal_stale'] = predict(data[19])[0] if not lag else base
            for seed in SEEDS:
                with np.load(F14/f'choices{s}_seed{seed}.npz') as f:
                    prior = f['primary'][target-lag]
                choices[f'f14_{seed}'] = prior
                if not lag:
                    for key,v in exchange(cost,nbr,prior).items():
                        choices[f'f14_{seed}_{key}'] = v
            np.savez(file,**choices,target=target,blocks=blocks)
            info.update(source=source,sha256=c.digest(file),scenario=s,lag=lag,n=len(base),
                        train_margin=min(v[0][lag][-1] for v in sources),
                        val_margin=data[lag][-1],gpu=torch.cuda.get_device_name())
            record.write_text(json.dumps(info,indent=2))
            print(s,lag,info,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
