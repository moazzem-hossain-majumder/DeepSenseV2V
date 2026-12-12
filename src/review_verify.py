"""Verify local artifacts, replay trained attention checkpoints, emit public receipts."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from src.attention_review import CACHE, OUT, Position, SEEDS, tr, tokens, c
from src.locked_eval_v1 import verify_frozen_checkpoints
from src.review_replay import LOCK, check


def main():
    manifest = json.loads((LOCK/'freeze.json').read_text())
    assert verify_frozen_checkpoints() == manifest['checkpoints']
    rows = []
    for s in c.SCENARIOS:
        data = c.DEST/f'val_{s}.npz'
        check(data,data.with_suffix('.sha256').read_text())
        with np.load(data) as f:
            ix,g,_ = tr.histories(f['gps'],f['times'],f['rows'],9)
        raw = torch.tensor(tokens(g),device='cuda')
        with np.load(tr.OUT/f'choices{s}.npz') as f:
            gps = f['shift_9']
        for arm in ['ce','rank']:
            for seed in SEEDS:
                name = f'{arm}_{s}_{seed}'
                rec = json.loads((OUT/f'{name}.json').read_text())
                model = CACHE/f'{name}.pt'
                file = CACHE/f'{name}.npz'
                check(file,rec['sha256'])
                net = Position().cuda().eval()
                state = torch.load(model,map_location='cuda',weights_only=True)
                net.load_state_dict(state['weights'])
                x = (raw-state['mu'])/state['sd']
                pred = gps.copy()
                with torch.inference_mode():
                    logits = torch.cat([net(chunk) for chunk in x.split(256)])
                    assert torch.isfinite(logits).all()
                    pred[ix] = torch.topk(logits,5,dim=1).indices.cpu().numpy()
                with np.load(file) as f:
                    np.testing.assert_array_equal(pred,f['picks'])
                rows.append(dict(s=s,arm=arm,seed=seed,epochs=len(rec['history']),best=rec['best'],
                                 patience_met=rec['stopped'],n=len(pred),replayed=len(ix),
                                 checkpoint_sha256=c.digest(model)))
                print(name,len(ix),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'verified.csv',index=False)
    (OUT/'environment.json').write_text(json.dumps(dict(python=sys.version.split()[0],
        system=platform.system(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,
        frozen_keys=len(manifest['checkpoints']),source={name:c.digest(c.ROOT/f'src/{name}.py') for name in
            ['attention_review','gps_attention_v1','review_score','review_replay','review_select',
             'review_verify','review_timing','power_neighbors','constrained_power','trajectory_v1']}),indent=2))


if __name__=='__main__':
    main()
