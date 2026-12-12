"""Score paired tracks, preserving intervention, fold and seed identities."""
import json
import numpy as np
import pandas as pd
from src.dhaka_channel import ROOT, OUT, ROUTES, CASES, TARGET
from src.dev_export import digest


def arrays():
    receipt = json.loads((OUT/'receipt.json').read_text())
    assert all(digest(ROOT/f)==v for f,v in receipt['sources'].items())
    result = {}
    for name,sha in receipt['artifacts'].items():
        path = ROOT/f'data/processed/dhaka_v2/{name}.npz'
        assert digest(path)==sha
        with np.load(path) as f:
            result[name] = dict(f)
    return receipt,result


def decisions(meta,data,sigma):
    ix = meta['sigmas'].index(sigma)
    def reshape(a):
        return a.reshape(len(meta['sigmas']),32,len(TARGET),5)[ix].astype(int)
    yield 'geometry',0,0,reshape(data['inputs']['geometry'])
    yield 'forward',0,0,np.broadcast_to(np.arange(30,35),(32,len(TARGET),5))
    for s in range(36,40):
        fold = data[f'fold{s}']
        yield 'gps',s,0,reshape(fold['gps'])
        for method in ['f14','robust']:
            for seed,a in zip(meta['seeds'],fold[method]):
                yield method,s,seed,reshape(a)


def summarize(df):
    keys = ['apl','hit','severe','exact']
    track = df.groupby(['case','method','track'])[keys].mean()
    rng = np.random.default_rng(218)
    draws = (rng.integers(0,8,(4000,4,8))+8*np.arange(4)[None,:,None]).reshape(4000,32)
    result = []
    for case in CASES:
        for method,ref in [('geometry','gps'),('forward','gps'),('gps','gps'),('f14','gps'),
                           ('robust','f14'),('robust','gps'),('f14','geometry')]:
            a = track.loc[(case,method)].to_numpy()
            d = a-track.loc[(case,ref)].to_numpy()
            lo,hi = np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            row = dict(case=case,method=method,reference=ref)
            for suffix,values in [('',a.mean(0)),('_delta',d.mean(0)),('_lo',lo),('_hi',hi)]:
                row.update(zip([k+suffix for k in keys],values))
            result.append(row)
    return pd.DataFrame(result)


def main(bundle=None,verify=False):
    meta,data = arrays() if bundle is None else bundle
    rows = []
    for case,(sigma,*_) in CASES.items():
        p = data[case]['power_dbm'][:,TARGET]
        for method,s,sd,ids in decisions(meta,data,sigma):
            assert ids.min()>=0 and ids.max()<256 and (np.diff(np.sort(ids),axis=-1)>0).all()
            gap = p.max(2)-np.take_along_axis(p,ids,axis=2).max(2)
            for i,a in enumerate(gap):
                rows.append(dict(case=case,method=method,fold=s,seed=sd,track=i,
                    route=list(ROUTES)[i//8],motion='pass' if i%2 else 'follow',
                    n=len(a),apl=a.mean(),hit=100*(a<=3).mean(),severe=100*(a>10).mean(),
                    exact=100*(a==0).mean(),middle_apl=a[(TARGET>=60)&(TARGET<140)].mean()))
    df = pd.DataFrame(rows)
    summary = summarize(df)
    for name,frame in [('tracks',df),('summary',summary)]:
        if verify:
            pd.testing.assert_frame_equal(frame,pd.read_csv(OUT/f'{name}.csv'),atol=1e-7,rtol=0)
        else:
            frame.to_csv(OUT/f'{name}.csv',index=False,float_format='%.9f')
    print(summary.query("reference=='gps'")[['case','method','apl','hit','severe']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
