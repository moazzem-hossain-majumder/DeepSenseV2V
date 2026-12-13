"""Frozen-decision reviewer comparisons. Generate before scoring. No fitted test parameters."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits

from src.review_replay import ROOT, LOCK, SEEDS, F14, check, interval, deficit
from src.gps_provenance import OUT, LOCAL
from src.locked_eval_v1 import compute_base_gps_inputs, histories_by_seq, verify_frozen_checkpoints
from src.constrained_power import c, tr, features, library
from src.review_select import leaf_sample
from src.review_timing import F11, F14 as POWER, features_b64, predict_f11_components, predict_f14_components
from src.study_v3_f11 import f11_build_action_sets, score_action_matrix
from src.study_v2_families import choose_from_scores

WIDTHS = (32,64,128,256)
VARIANTS = ('f14','no_gate','no_pairs','boost_only','trees_only','penalty0','penalty1',
            'penalty2','equal','common','common_single')
MANIFEST = json.loads((LOCK/'freeze.json').read_text())


def read(path):
    return json.loads(path.read_text())


def source(s):
    shard = ROOT/f'data/processed/locked_eval_v1/test_{s}.npz'
    picks = LOCK/f'choices_test_{s}.npz'
    check(shard,MANIFEST['shards'][f'test_{s}'])
    check(picks,MANIFEST['choices_hashes']['test'][str(s)])
    return shard,picks


def variants(b,d,order,base,anchors,cfg):
    opts = f11_build_action_sets(order,base,anchors)
    power = {k:d[k+'_db'] for k in ('hl','hr','el','er')}
    for name in VARIANTS:
        common = name.startswith('common')
        w = .5 if name=='equal' or common else cfg['w_db']
        lam = float(name[-1]) if name.startswith('penalty') else cfg['lam']
        kind = {'trees_only':'et','boost_only':'hgb'}.get(name,'blend')
        def scores(values):
            return score_action_matrix(values,kind,order,base,anchors,lam)
        score = (1-w)*scores(b)+w*(scores(power)/15.)
        if name in ('no_pairs','common_single'):
            score[:,160:] = -np.inf
        ids = choose_from_scores(score,opts,base,.005)
        gate = b['ex']>.15 if common or cfg['gate_kind']=='excl' else d['k64_db']>1.5
        yield name, ids if name=='no_gate' else np.where(gate[:,None],ids,base)


@torch.no_grad()
def gpu_greedy(cost, w):
    x = torch.as_tensor(cost,device='cuda',dtype=torch.float64)
    u = (1-w)*15*(x<=3).double()+w*(15-x).clamp_min(0)
    top = torch.zeros_like(x[:,:,:1])
    used = torch.zeros_like(x[:,0],dtype=torch.bool)
    picks = []
    for _ in range(5):
        score = torch.maximum(top,u).sum(1).masked_fill(used,-torch.inf)
        j = score.argmax(1,keepdim=True)
        used.scatter_(1,j,True)
        top = torch.maximum(top,u.gather(2,j[:,None].expand(-1,x.shape[1],-1)))
        picks.append(j)
    return torch.cat(picks,1).cpu().numpy()


def generate(s):
    shard,arch = source(s)
    with np.load(shard) as f:
        g,t,rows,seq = (f[k] for k in ['gps','times','rows','seq_index'])
    meta = read(tr.PRIOR/f'fold{s}.json')
    dist,_,_,short,_,order = compute_base_gps_inputs(g,t,meta['offset'],meta['base'])
    full = np.argsort(np.minimum(.5*(np.roll(dist,meta['offset'],axis=1)/.35)**2,20),kind='stable')
    np.testing.assert_array_equal(full[:,:64],order)
    ix,a,t9 = histories_by_seq(g,t,rows,seq,9)
    x = np.column_stack((short[ix],tr.trajectory(a,t9)[0])).astype('f')
    with np.load(arch) as ar:
        gps = ar['gps_shift9']
        ref = np.stack([ar[f'{F14}_seed{k}'] for k in SEEDS])
        result = {'gps':gps[None],'fixed':ar['const_rescue_1'][None]}
    def put(name,j):
        if name not in result:
            result[name] = []
        ids = gps.copy()
        ids[ix] = j
        result[name].append(ids)
    cfg = read(POWER/f'fold{s}.json')['config']
    assert cfg['tau']==.005 and cfg['lam']==1.5
    anchors = read(F11/f'fold{s}.json')['anchors']
    xv = features_b64(x,order[ix],gps[ix])
    binary,continuous = [joblib.load(path/f'fold{s}.joblib')['seed_models'] for path in (F11,POWER)]
    for k in SEEDS:
        b = predict_f11_components(binary[k],xv)
        d = predict_f14_components(continuous[k],xv)
        for name,j in variants(b,d,order[ix],gps[ix],anchors,cfg):
            put(name,j)
    np.testing.assert_array_equal(result['f14'],ref)
    del binary,continuous
    off,scale,search,cost = library(s)
    assert off==meta['offset']
    fit = np.asarray(search._fit_X)
    q = scale.transform(features(x,order[ix]))
    idx = search.kneighbors(q,return_distance=False)
    db = np.concatenate([c.train(i)[2][np.arange(len(c.train(i)[2]))%187>=8] for i in c.SCENARIOS if i!=s])
    np.testing.assert_array_equal(db.max(1,keepdims=True)-db,cost)
    power = 10**(db.astype(float)/10)
    votes = np.zeros((len(ix),256),int)
    np.add.at(votes,(np.arange(len(ix))[:,None],db.argmax(1)[idx]),1)
    put('winner',np.argsort(-votes,kind='stable')[:,:5])
    mean = np.concatenate([power[part].mean(1) for part in np.array_split(idx,1+len(idx)//128)])
    for width in WIDTHS:
        allowed = np.zeros_like(mean,dtype=bool)
        np.put_along_axis(allowed,full[ix,:width],True,axis=1)
        put(f'mean{width}',np.argsort(-np.where(allowed,mean,-np.inf),kind='stable')[:,:5])
    for k in SEEDS:
        nbr = leaf_sample(fit,cost,q,k)
        for arm,w in [('hit',0.),('mix',.5),('power',1.)]:
            put('forest_'+arm,np.concatenate([gpu_greedy(cost[part],w) for part in
                                              np.array_split(nbr,1+len(ix)//128)]))
    np.savez(LOCAL/f'pred{s}.npz',**result,full=full.astype('uint8'))
    print('decisions',s,flush=True)


def summarize(raw):
    keys = ['hit','apl','severe']
    out = []
    for scope,part in raw.groupby('scope'):
        ref = part[part.method=='f14'].set_index(['s','block']).sort_index()
        for name,g in part.groupby('method'):
            m = g.set_index(['s','block']).sort_index()
            assert m.n.equals(ref.n)
            delta = ['d_'+k for k in keys]
            m[delta] = m[keys]-ref[keys]
            a = interval(m.reset_index(),keys+delta)
            out.append(a.assign(scope=scope,method=name,n=m.n.sum(),blocks=len(m),scenarios=m.index.levels[0].size))
    return pd.concat(out)


def score():
    records,widths = [],[]
    for s in c.SCENARIOS:
        with np.load(source(s)[0]) as f, np.load(LOCAL/f'pred{s}.npz') as pred, np.load(LOCAL/f'test_{s}.npz') as flags:
            p,blocks = f['profiles'],f['blocks']
            for width in WIDTHS:
                gap = p.max(1)-np.take_along_axis(p,pred['full'][:,:width],1).max(1)
                for b in np.unique(blocks):
                    z = gap[blocks==b]
                    widths.append(dict(s=s,block=b,k=width,n=len(z),excluded=int((z>3).sum()),hit=100*(z<=3).mean()))
            for name in pred.files:
                if name=='full':
                    continue
                ids = pred[name]
                gaps = np.stack([deficit(p,j) for j in ids])
                scopes = {'all':np.ones(len(p),bool)}
                if name in ('gps','f14','fixed','forest_power','winner','mean256'):
                    scopes.update(ontime=flags['ontime'],matched=flags['early'],lag19=flags['early'])
                for scope,keep in scopes.items():
                    if scope=='lag19':
                        assert np.all(blocks[keep]==blocks[np.flatnonzero(keep)-19])
                        a = np.stack([deficit(p[keep],j[np.flatnonzero(keep)-19]) for j in ids])
                    else:
                        a = gaps[:,keep]
                    for b in np.unique(blocks[keep]):
                        v = a[:,blocks[keep]==b]
                        records.append(dict(s=s,block=b,scope=scope,method=name,n=v.shape[1],
                            hit=100*(v<=3).mean(),apl=v.mean(dtype=float),severe=100*(v>10).mean()))
    raw = pd.DataFrame(records)
    k = pd.DataFrame(widths)
    assert k[k.k==64].excluded.sum()==3193 and k[k.k==256].excluded.sum()==0
    table = summarize(raw)
    ref = table.loc['mean'].query("scope=='all' and method=='f14'").iloc[0]
    np.testing.assert_allclose([ref.hit,ref.apl],[84.10626969,2.88433244])
    raw.to_csv(OUT/'blocks.csv',index=False)
    k.to_csv(OUT/'pools.csv',index=False)
    table.to_csv(OUT/'results.csv',index_label='stat')
    print(table.loc['mean'].round(4).to_string())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        assert verify_frozen_checkpoints()==MANIFEST['checkpoints']
        for scenario in c.SCENARIOS:
            generate(scenario)
        receipt = {str(s):c.digest(LOCAL/f'pred{s}.npz') for s in c.SCENARIOS}
        receipt.update(gpu=torch.cuda.get_device_name(),source=c.digest(Path(__file__)))
        (OUT/'decisions.json').write_text(json.dumps(receipt,indent=2))
        score()
