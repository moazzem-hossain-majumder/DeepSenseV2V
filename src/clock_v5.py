"""Audit filename clocks without using RF labels for alignment or shifting rows."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.gps_provenance import seconds, ROOT

OUT = ROOT/'results/selection_v5'


def main():
    rows=[]
    for s in range(36,40):
        df=pd.read_csv(ROOT/f'data/raw/scenario{s}/scenario{s}.csv')
        t=seconds(df.timestamp)
        for sensor in ['unit1_pwr1','unit1_pwr2','unit1_pwr3','unit1_pwr4','unit1_rgb5','unit1_gps1','unit2_gps1']:
            delta=np.rint((seconds(df[sensor])-t)*1e6).astype(int)
            rows.append(dict(s=s,sensor=sensor,n=len(t),minimum_us=delta.min(),
                             median_us=np.median(delta),maximum_us=delta.max(),
                             distinct_offsets=len(np.unique(delta))))
        if s==36:
            keys=[k for k in df if k+'_v2' in df]
            assert len(keys)==12 and all(df[k].equals(df[k+'_v2']) for k in keys)
            with np.load(ROOT/'data/processed/locked_eval_v1/test_36.npz') as f:
                y=pd.Index(df.abs_index).get_indexer(f['targets'])
                assert (y>=0).all()
                lead=seconds(df.unit1_pwr1)[y]-f['times'][:,-1]
                print('test, negative, min/median/max (ms)',len(y),(lead<0).sum(),
                      np.round(np.percentile(lead,[0,50,100])*1000,3))
    OUT.mkdir(exist_ok=True)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'clocks.csv',index=False)
    print(table[table.s==36].to_string(index=False))


if __name__=='__main__':
    main()
