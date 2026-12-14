"""Post-scoring overlap check. No model or threshold selection."""
import numpy as np
import pandas as pd
from src.motion_v6 import v,OUT,SC,SEEDS,gps,motions
from src.review_replay import deficit


def main(split):
    records=[]
    grid=[]
    for s in SC:
        rec=gps(s,split)
        _,_,z,vel=motions(rec[2],rec[3])
        r=np.linalg.norm(z[:,-1,1],axis=1)
        speed=np.linalg.norm(vel[:,:,0],axis=2).mean(1)
        still=np.linalg.norm(vel[:,-1,0],axis=1)==0
        b=rec[-1]
        with np.load(v.c.DEST/f'{split}_{s}.npz') as f:
            p=f['profiles'][np.arange(len(f['blocks']))%187>=27]
        sl=slice(0,len(b)) if split=='train' else slice(-len(b),None)
        with np.load(v.CACHE/f'k64_s{s}.npz') as f:
            base=deficit(p,f['gps'][sl])
            exclusion=p.max(1)-np.take_along_axis(p,f['order'][sl],1).max(1)>3
        for seed in SEEDS:
            with np.load(v.CACHE/f'k64_s{s}_{seed}.npz') as f:
                gap=deficit(p,f['full'][sl])
            raw=pd.DataFrame(dict(s=s,block=b,seed=seed,slow=speed<3,near=r<20,stationary_step=still,
                n=1,excluded=exclusion,recovered=exclusion&(gap<=3),gps_hits=base<=3,hits=gap<=3,
                saved_db=base.astype(float)-gap))
            records.append(raw.groupby(['s','block','seed','slow','near','stationary_step'],as_index=False).sum())
            for vmax in (2,3,4):
                for rmax in (15,20,25):
                    inside=(speed<vmax)&(r<rmax)
                    group=raw.drop(columns=['slow','near','stationary_step']).assign(inside=inside)
                    grid.append(group.groupby(['s','block','seed','inside'],as_index=False).sum().assign(
                        speed=vmax,distance=rmax))
    result=pd.concat(records)
    assert result.n.sum()==(14240 if split=='val' else 46720)*3
    result.to_csv(OUT/f'{split}_overlap.csv',index=False)
    pd.concat(grid).to_csv(OUT/f'{split}_grid.csv',index=False)
    print(result.groupby(['s','slow','near']).sum(numeric_only=True)[['n','excluded','recovered','gps_hits','hits']]/3)
    print(result.groupby(['s','stationary_step']).sum(numeric_only=True)[['n','excluded','recovered']]/3)


if __name__=='__main__':
    for split in ('train','val'):
        main(split)
