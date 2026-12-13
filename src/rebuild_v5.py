"""Independent clean-clone entry point. No Swin, previous checkpoints or test profiles."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from src.dev_export import read_power,digest,ROOT

RUN=ROOT/'.project-local/rebuild_v5'
DATA=RUN/'data/processed'
SHARDS=DATA/'isolated_v1'
REPORT=RUN/'results/selection_v5'


def export(s):
    counts=json.loads((ROOT/'results/split_identity_v1/evidence.json').read_text())['scenarios'][str(s)]['windows']
    n,r=divmod(counts['train']+counts['val'],187)
    assert not r
    folder=ROOT/f'data/raw/scenario{s}'
    frame=pd.read_csv(folder/f'scenario{s}.csv',nrows=n*200)
    assert len(frame)==n*200 and frame.groupby('seq_index').size().eq(200).all()
    ids=frame.abs_index.to_numpy()
    starts=(np.arange(n)[:,None]*200+np.arange(187)).ravel()
    t=pd.to_timedelta(frame.timestamp.str.replace('-',':',regex=False)).dt.total_seconds().to_numpy()
    coords=frame[[f'unit{u}_gps1_{k}' for u in (1,2) for k in ('lat','lon','hdop')]].to_numpy()
    b=np.cumsum(np.r_[0,np.diff(ids)>25])
    cut=counts['train']
    assert b[starts[cut-1]+13]<b[starts[cut]]
    assert np.all(ids[starts+13]-ids[starts]==13)
    for split,a in [('train',starts[:cut]),('val',starts[cut:])]:
        path=SHARDS/f'{split}_{s}.npz'
        record=path.with_suffix('.sha256')
        if record.exists():
            assert digest(path)==record.read_text()
            continue
        x=a[:,None]+np.arange(0,10,2)
        y=a+13
        paths=frame[[f'unit1_pwr{i}' for i in range(1,5)]].to_numpy()[y]
        with ThreadPoolExecutor(4) as pool:
            p=np.array(list(pool.map(read_power,((folder,v) for v in paths))),dtype=np.float32)
        np.testing.assert_array_equal(p.argmax(1),frame['unit1_overall-beam'].to_numpy()[y])
        np.savez(path,gps=coords[x],times=t[x],rows=ids[x],blocks=b[y],targets=ids[y],profiles=p)
        record.write_text(digest(path))
        print(path.name,len(y),flush=True)


def reference(fit):
    from src import refit_joint_v4 as old
    from joblib import parallel_backend
    train={s:old.histories(s,'train') for s in fit.c.SCENARIOS}
    pairs={}
    for s in fit.c.SCENARIOS:
        path=DATA/f'joint_v4/refit{s}_19.npz'
        if not path.exists():
            sources=[j for j in train if j!=s]
            parts=[]
            for j in sources:
                pair=tuple(i for i in sources if i!=j)
                if pair not in pairs:
                    pairs[pair]=old.fit([train[i] for i in pair],19)
                x,o,b,_=old.design(train[j],19,pairs[pair])
                parts.append((x,o,b,train[j][2],np.full(len(b),j)))
            x,o,b,p,sc=[np.concatenate(v) for v in zip(*parts)]
            anchors=old.mine_anchors(p,o,sc,mode='scenario_balanced')
            args=old.features_b64(x,o,b),p,o,b,anchors,old.scenario_weights(sc),218
            with parallel_backend('threading'):
                a=old.fit_f11_models(*args)
                d=old.fit_f14_models(*args)
            x,o,b,_=old.design(old.histories(s,'val'),19,old.fit([train[j] for j in sources],19))
            f=old.features_b64(x,o,b)
            pred=old.decode_f14(old.predict_f11_components(a,f),old.predict_f14_components(d,f),
                                 old.CFG,o,b,anchors)
            np.savez(path,refit=pred)
        with np.load(path) as f:
            assert hashlib.sha256(f['refit'].tobytes()).hexdigest()==json.loads(
                (ROOT/'results/selection_v5/parity.json').read_text())[str(s)]


def main():
    for path in [SHARDS,REPORT,DATA/'joint_v4']:
        path.mkdir(exist_ok=True,parents=True)
    os.environ['JOBLIB_TEMP_FOLDER']=str(RUN)
    from src import selection_v5 as fit
    from src import direct_v5,score_v5,serve_v5
    from threadpoolctl import threadpool_limits
    for s in range(36,40):
        export(s)
    inputs=json.loads((ROOT/'results/selection_v5/inputs.json').read_text())
    assert len(inputs)==8
    for name,digests in inputs.items():
        with np.load(SHARDS/f'{name}.npz') as f:
            assert {k:hashlib.sha256(f[k].tobytes()).hexdigest() for k in f.files}==digests
    fit.c.DEST=SHARDS
    fit.ROOT=RUN
    for module in (fit,direct_v5,score_v5,serve_v5):
        module.CACHE=DATA/'selection_v5'
        module.OUT=REPORT
    with threadpool_limits(limits=1):
        reference(fit)
        fit.main()
        direct_v5.main()
        score_v5.main()
        pd.DataFrame(row for s in fit.c.SCENARIOS for k in fit.WIDTHS
                     for row in serve_v5.benchmark(s,k)).to_csv(REPORT/'latency.csv',index=False)
    for split in ('train','val'):
        fn=f'{split}_summary.csv'
        pd.testing.assert_frame_equal(pd.read_csv(REPORT/fn),pd.read_csv(ROOT/'results/selection_v5'/fn),
                                      atol=1e-5,rtol=0)


if __name__=='__main__':
    main()
