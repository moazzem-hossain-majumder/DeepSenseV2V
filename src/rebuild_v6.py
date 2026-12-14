"""Use a completed isolated v5 reconstruction, never replace released receipts."""
import os
import pandas as pd
from threadpoolctl import threadpool_limits
from src import rebuild_v5 as prior,selection_v5 as v,direct_v5,score_v5
from src import motion_v6,predict_v6,score_v6,regimes_v6


def main():
    root=prior.ROOT/'.project-local/rebuild_v6'
    data=root/'data'
    out=root/'results'
    data.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    os.environ['JOBLIB_TEMP_FOLDER']=str(root)
    v.c.DEST=prior.SHARDS
    for mod in (v,direct_v5,score_v5):
        mod.CACHE=prior.DATA/'selection_v5'
        mod.OUT=prior.REPORT
    for mod in (motion_v6,predict_v6,score_v6,regimes_v6):
        mod.CACHE=data
        mod.OUT=out
    with threadpool_limits(limits=1):
        score_v5.verify()
        motion_v6.main()
        predict_v6.main()
        score_v6.main()
        for split in ('train','val'):
            regimes_v6.main(split)
            for name in ('summary','overlap','grid'):
                fn=f'{split}_{name}.csv'
                pd.testing.assert_frame_equal(pd.read_csv(out/fn),
                    pd.read_csv(prior.ROOT/'results/mechanism_v6'/fn),atol=1e-5,rtol=0)


if __name__=='__main__':
    main()
