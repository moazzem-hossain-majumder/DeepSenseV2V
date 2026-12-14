"""Independent simulation task. Uses provider's orientation-aware beam amplitudes."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import hashlib,json,io,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/feedback_v8'
URL='https://nextcloud.lasseufpa.org/s/mrzEiQXE83YE3kg/download'


def inputs():
    files=[ROOT/'data/raw'/k for k in ['coord_input.npz','beams_output.npz']]
    if not all(p.exists() for p in files):
        import requests
        with requests.get(URL,stream=True,timeout=60) as r:
            r.raise_for_status()
            data=bytearray()
            for buf in r.iter_content(2**20):
                data.extend(buf)
                if len(data)>140*2**20:
                    raise RuntimeError('Provider archive changed. Supply the two original NPZs locally.')
                if b'beam_output/beams_output.npz' in data and b'lidar_input/' in data:
                    break
        for p,key in zip(files,[b'coord_input/coord_input.npz',b'beam_output/beams_output.npz']):
            i=data.index(b'PK\x03\x04',data.index(key))
            j=data.index(b'PK\x05\x06',i)+22
            body=data[i:j]
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                assert z.testzip() is None
            if not p.exists():
                p.write_bytes(body)
    return files


def main():
    from src.direct_v5 import gpu_greedy
    from src.predict_v6 import restricted
    paths=inputs()
    digests={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    x=np.load(paths[0])['coordinates']
    a=np.abs(np.load(paths[1])['output_classification'])
    assert x.shape==(11194,2) and a.shape==(11194,8,32)
    p=20*np.log10(a.reshape(len(x),256))
    assert np.isfinite(p).all()
    gap=p.max(1,keepdims=True)-p
    n=int(len(x)*.8)
    dist,idx=NearestNeighbors(n_neighbors=128).fit(x[:n]).kneighbors(x[n:])
    results=[]
    for i in np.array_split(np.arange(len(idx)),24):
        costs=gap[idx[i]]
        mean=(10**(p[idx[i]]/10)).mean(1)
        pool=np.argsort(-mean,axis=1,kind='stable')[:,:64]
        masks={'nearest_power':pool[:,:5],'ceiling':pool}
        for label,w in [('cover',0.),('power',1.)]:
            masks[label]=gpu_greedy(costs,w)
            masks[label+'_pool']=restricted(costs,pool,w)
        for key,ids in masks.items():
            d=np.take_along_axis(gap[n:][i],ids,1).min(1)
            results.append(dict(method=key,n=len(i),hits=(d<=3).sum(),loss=d.sum(),severe=(d>10).sum()))
    totals=pd.DataFrame(results).groupby('method').sum()
    totals['coverage']=100*totals.hits/totals.n
    totals['mean_db']=totals.loss/totals.n
    totals.to_csv(OUT/'external.csv')
    (OUT/'external.json').write_text(json.dumps(dict(source=URL,sha256=digests,train=n,
        evaluation=len(idx),exact_coordinate_matches=int((dist[:,0]==0).sum())),indent=2))
    print(totals)


if __name__=='__main__':
    main()
