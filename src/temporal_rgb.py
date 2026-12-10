"""Extract development-only temporal RGB descriptors and fit matched GPS controls."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import joblib
from src import trajectory_v1 as tr
from src.trajectory_v1 import c

OUT = c.ROOT/'results/temporal_rgb_v1'
CACHE = c.ROOT/'data/processed/swin_comparison_v1'
ARMS = ('gps','both','rgb5','rgb6','static','permuted')


def describe(a):
    # N x time x camera x cell x channel
    magnitude = np.linalg.norm(a,axis=-1)
    assert np.isfinite(magnitude).all() and magnitude.min()>0
    unit = a/magnitude[...,None]
    changes = 1-np.einsum('ntvij,ntvij->ntvi',unit[:,1:],unit[:,:-1])
    across = 1-np.einsum('nvij,nvij->nvi',unit[:,0],unit[:,-1])
    cells = changes.mean(1)
    temporal = np.stack([cells.mean(2),changes.mean(3).std(1),changes[:,-2:].mean((1,3)),
                         across.mean(2),cells[:,:,::2].mean(2)-cells[:,:,1::2].mean(2),
                         cells[:,:,:2].mean(2)-cells[:,:,2:].mean(2)],axis=2)
    last = unit[:,-1]
    static = np.concatenate([magnitude[:,-1],1-(last[:,:,0]*last[:,:,1]).sum(2,keepdims=True),
                             1-(last[:,:,2]*last[:,:,3]).sum(2,keepdims=True)],axis=2)
    return temporal,static


@lru_cache(maxsize=4)
def verify(s):
    path = CACHE/f's{s}.npy'
    h = c.digest(path)
    assert h==json.loads(path.with_suffix('.json').read_text())['sha256']
    return h


def visual(s,split):
    assert split in ('train','val') and s in c.SCENARIOS
    cache = np.load(CACHE/f's{s}.npy',mmap_mode='r')
    with np.load(c.DEST/f'train_{s}.npz') as src:
        count = len(src['rows'])
    with np.load(c.DEST/f'{split}_{s}.npz') as f:
        assert verify(s)==str(f['feature_hash'])
        rows,expected = f['rows'],f['features']
    assert count%187==len(rows)%187==0
    j = np.arange(len(rows))
    start = (j//187+(count//187 if split=='val' else 0))*200+j%187
    assert np.all(np.diff(rows[:,-1].reshape(-1,187),axis=1)==1)
    ix = j[j%187>=8]
    for batch in np.array_split(j,1+len(j)//256):
        ids = start[batch,None]+np.arange(0,9,2)
        pooled = cache[ids].astype('f').mean(2).mean(1)
        np.testing.assert_allclose(pooled,expected[batch],rtol=1e-5,atol=1e-6)
    parts = []
    for batch in np.array_split(ix,1+len(ix)//192):
        ids = start[batch,None]+np.arange(-8,9,2)
        assert np.all(ids//200==start[batch,None]//200)
        parts.append(describe(cache[ids].astype('f').reshape(len(batch),9,2,4,280)))
    temporal,static = [np.concatenate(items) for items in zip(*parts)]
    return ix,temporal,static


@lru_cache(maxsize=4)
def training_visual(s):
    return visual(s,'train')


def augment(x,views,s,train):
    time,still = views
    both = time.reshape(len(x),-1)
    perm = np.random.default_rng(218+s).permutation(len(x)) if train else np.arange(len(x))
    return dict(gps=x,both=np.column_stack((x,both)),rgb5=np.column_stack((x,time[:,0])),
                rgb6=np.column_stack((x,time[:,1])),static=np.column_stack((x,still.reshape(len(x),-1))),
                permuted=np.column_stack((x,both[perm])))


def sources():
    return {**tr.sources(),'fusion':c.digest(Path(__file__)),
            'fusion_protocol':c.digest(c.ROOT/'paper/TEMPORAL_RGB_V1.md'),
            **{f'image{s}':verify(s) for s in c.SCENARIOS}}


def main():
    OUT.mkdir(exist_ok=True)
    files = sources()
    hashes = {}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i!=s]
        prior = json.loads((tr.PRIOR/f'fold{s}.json').read_text())
        assert prior['train']==ids
        path = OUT/f'fold{s}.json'
        if not path.exists():
            parts,labels = [],[]
            for i in ids:
                ix,_,x,_,y = tr.design(*c.train(i),tr.raw(i),9,prior)
                indices,time,still = training_visual(i)
                np.testing.assert_array_equal(indices,ix)
                parts.append(augment(x,(time,still),i,True))
                labels.append(y)
            target = np.concatenate(labels)
            models = {}
            for key in ARMS:
                models[key] = c.model(np.concatenate([a[key] for a in parts]),target,prior['matched_leaf'])
                print(s,key,len(target),flush=True)
            tmp = path.with_suffix('.tmp')
            joblib.dump(models,tmp)
            model_path = path.with_suffix('.joblib')
            tmp.replace(model_path)
            tmp.write_text(json.dumps(dict(train=ids,files=files,n=len(target),
                                           sha256=c.digest(model_path)),indent=2))
            tmp.replace(path)
        meta = json.loads(path.read_text())
        assert meta['files']==files and c.digest(path.with_suffix('.joblib'))==meta['sha256']
        hashes[str(s)] = c.digest(path)
    (OUT/'freeze.json').write_text(json.dumps(hashes,indent=2))


if __name__=='__main__':
    main()
