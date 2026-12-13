"""Audit only timestamps and row IDs. No logged power values are needed."""
import numpy as np
import pandas as pd
from src.clock_v5 import seconds, ROOT, OUT
from src.dev_export import DEST


def audit():
    for s in range(36,40):
        df=pd.read_csv(ROOT/f'data/raw/scenario{s}/scenario{s}.csv')
        loc=pd.Index(df.abs_index)
        radio=np.minimum.reduce([seconds(df[f'unit1_pwr{i}']) for i in range(1,5)])
        csv=seconds(df.timestamp)
        gps=np.maximum(seconds(df.unit1_gps1),seconds(df.unit2_gps1))
        for split in ('train','val','test'):
            if split=='test' and s!=36:
                continue
            nominal=split=='test'
            folder=ROOT/'data/processed/locked_eval_v1' if nominal else DEST
            with np.load(folder/f'{split}_{s}.npz') as f:
                rows,y=f['rows'],f['targets']
            i=np.arange(len(y))
            if not nominal:
                i=i[i%187>=27]
            stop=rows[i if nominal else i-19,-1]
            assert np.all(y[i]-stop==(5 if nominal else 24))
            idx=loc.get_indexer(y[i])
            ids=loc.get_indexer((stop[:,None]-np.arange(0,9 if nominal else 17,2)).ravel()).reshape(len(i),-1)
            assert ids.min()>=0 and idx.min()>=0
            assert (df.seq_index.to_numpy()[ids]==df.seq_index.to_numpy()[idx,None]).all()
            end=np.minimum(csv[idx],radio[idx])
            margin=end-gps[ids].max(1)-.5
            if not nominal:
                assert margin.min()>=1
            row=dict(s=s,split=split,n=len(i),delay=0 if nominal else 19)
            for key,v in [('csv_lead',csv[idx]-csv[ids[:,0]]),('rf_lead',radio[idx]-csv[ids[:,0]]),
                          ('margin',margin)]:
                for label,num in zip(('min','median','max'),np.percentile(v,[0,50,100])):
                    row[f'{key}_{label}_us']=round(num*1e6)
            yield row


if __name__=='__main__':
    pd.DataFrame(audit()).to_csv(OUT/'margins.csv',index=False)
