"""Build a standalone replay of one following and one passing track."""
import base64
import json
import numpy as np
import torch
from src.dhaka_channel import OUT, ROOT, CASES, ROUTES, TARGET, track
from src.dhaka_replay import reconstruct
from src.dhaka_score import decisions


def build():
    torch.set_num_threads(4)
    meta,data = reconstruct()
    sample = {}
    for i in [0,1]:
        a = track(next(iter(ROUTES)),i)
        item = {k:a[k].round(2).tolist() for k in ['rx','tx']}
        for case,(sigma,*_) in CASES.items():
            p = data[case]['power_dbm'][i,TARGET]
            ids = {k:b[i].tolist() for k,s,seed,b in decisions(meta,data,sigma)
                   if s in (0,36) and seed in (0,218)}
            deficit = p.max(1,keepdims=True)-p
            encoded = np.minimum(deficit*100,65535).round().astype('<u2')
            item[case] = dict(ids=ids,db=base64.b64encode(encoded.tobytes()).decode(),
                              best=p.argmax(1).tolist())
        sample[i] = item
    template = (ROOT/'paper/dhaka_view.html').read_text(encoding='utf8')
    (OUT/'replay.html').write_text(template.replace('/*DATA*/{}',json.dumps(sample,separators=(',',':'))),
                                   encoding='utf8')


if __name__=='__main__':
    build()
