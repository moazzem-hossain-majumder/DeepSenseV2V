"""Trace released positions to CSV rows without reading any power profiles."""
import numpy as np
import pandas as pd
from src.review_replay import ROOT, OUT as PREVIOUS, check

OUT = PREVIOUS.parent/'review_v3'
LOCAL = ROOT/'data/processed/review_v3'


def seconds(x):
    stamp = x.str.extract(r'(\d\d-\d\d-\d\d\.\d+)')[0]
    assert stamp.notna().all()
    return pd.to_timedelta(stamp.str.replace('-',':')).dt.total_seconds().to_numpy()


def histories(index, seq):
    start = np.maximum.accumulate(np.where(np.r_[True,np.diff(seq)!=0],np.arange(len(seq)),0))
    pos = np.arange(len(seq))-start
    old = np.arange(len(seq))[:,None]-np.arange(8,0,-2)
    extra = np.where(pos[:,None]>=8,index[old,0],index[:,0:1])
    return np.column_stack((extra,index)),pos


def audit(s):
    path = ROOT/f'data/raw/scenario{s}/scenario{s}.csv'
    df = pd.read_csv(path,dtype=str)
    t = seconds(df.timestamp)
    times = np.stack([seconds(df[f'unit{i}_gps1']) for i in (1,2)],1)
    power = np.stack([seconds(df[f'unit1_pwr{i}']) for i in range(1,5)],1)
    idx = pd.Index(df.abs_index.astype(int))
    assert idx.is_unique
    gps = df[[f'unit{i}_gps1_{k}' for i in (1,2) for k in ('lat','lon','hdop')]].astype(float).to_numpy()
    labels = df[[f'unit{i}_gps1_{k}' for i in (1,2) for k in ('altitude','hdop','pdop','vdop')]]
    proxy = np.column_stack([a.str.contains(r'\.\d{5,}$',na=False) for _,a in labels.items()]).any(1)
    for split in ('train','val','calib','test'):
        folder = 'isolated_v1' if split in ('train','val') else 'locked_eval_v1'
        shard = ROOT/f'data/processed/{folder}/{split}_{s}.npz'
        check(shard,shard.with_suffix('.sha256').read_text().strip())
        with np.load(shard) as f:
            rows, targets = f['rows'],f['targets']
            x = idx.get_indexer(rows.ravel()).reshape(rows.shape)
            y = idx.get_indexer(targets)
            assert min(x.min(),y.min())>=0
            np.testing.assert_allclose(gps[x],f['gps'],rtol=0,atol=1e-8)
            np.testing.assert_allclose(t[x],f['times'],rtol=0,atol=1e-6)
            seq = df.seq_index.to_numpy()[x[:,-1]]
            hist,pos = histories(x,seq.astype(int))
            assert (df.seq_index.to_numpy()[hist]==seq[:,None]).all()
            end = t[x[:,-1]]
            latest = times[hist].max((1,2))
            delay = latest-end
            assert (t[y]>end).all()
            masks = dict(ontime=delay<=0,unflagged=~proxy[hist].any(1),early=pos>=19)
            early = np.flatnonzero(masks['early'])
            assert (seq[early]==seq[early-19]).all()
            # Delay the complete frozen decision. Bound endpoint availability under
            # either CSV reference or the earliest power filename clock.
            budget = np.minimum(t[y],power[y].min(1))-.5-latest[np.maximum(0,np.arange(len(seq))-19)]
            masks['early'] &= budget>=1
            np.savez(LOCAL/f'{split}_{s}.npz',**masks)
            yield dict(s=s,split=split,n=len(x),unit1_late=(times[x[:,-1],0]>end).sum(),
                unit2_late=(times[x[:,-1],1]>end).sum(),late=(delay>0).sum(),
                max_late_ms=1000*delay.max(),precision_flag=proxy[hist].any(1).sum(),
                ontime_unflagged=(masks['ontime']&masks['unflagged']).sum(),
                earliest_csv_lead_ms=1000*(t[y]-latest).min(),
                min_rf_offset_ms=1000*(power[y].min(1)-t[y]).min(),
                max_rf_offset_ms=1000*(power[y].max(1)-t[y]).max(),
                early=masks['early'].sum(),min_margin_ms=1000*budget[masks['early']].min())


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    summary=pd.DataFrame(row for s in range(36,40) for row in audit(s))
    summary.to_csv(OUT/'timing_audit.csv',index=False)
    print(summary.round(2).to_string(index=False))
