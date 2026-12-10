"""Fold-local controls and verified inputs for the exploratory K20 comparison."""
from itertools import combinations
import numpy as np
from src.dev_export import BASE, DEST, digest
from src.conservative_geometry import observed_geometry, wrap

SCENARIOS = (36,37,38,39)
SPREAD = [0,4,9,14,19]


def optimal(useful):
    # Subset sums count rows missed by each possible five-rank action.
    k = useful.shape[1]
    bits = 1 << np.arange(k)
    misses = np.bincount(useful.astype(int) @ bits, minlength=2**k)
    for bit in bits:
        view = misses.reshape(-1, 2*bit)
        view[:,bit:] += view[:,:bit]
    choices = np.array(list(combinations(range(k),5)))
    return choices[misses[bits.sum()-bits[choices].sum(1)].argmin()]


def shard(s, split):
    assert s in SCENARIOS and split in ('train','val')
    path = DEST/f'{split}_{s}.npz'
    assert digest(path) == path.with_suffix('.sha256').read_text()
    with np.load(path) as d:
        g, t = d['gps'], d['times']
        a, b, ctx = observed_geometry(g[:,:,:2],g[:,:,3:5],t)
        dist = np.abs(wrap(a.astype('f')[:,None]-np.linspace(-np.pi,np.pi,256))).astype('f')
        features = np.column_stack([ctx,np.sin(a),np.cos(a),np.sin(b),np.cos(b),
                                    g[:,-1,[2,5]],g[:,-1,:2]-g[:,-1,3:5],d['features']]).astype('f')
        assert np.isfinite(features).all()
        return features, dist, d['profiles'], d['blocks']


def ranks(dist, offset):
    logits = np.maximum(-.5*(np.roll(dist,offset,axis=1)/.35)**2,-20)
    return np.argsort(-logits,axis=1,kind='stable')[:,:20]


def validation(s,offset):
    x,d,p,blocks = shard(s,'val')
    r = ranks(d,offset)
    with np.load(BASE/f'baseline_without{s}_unseen.npz') as saved:
        np.testing.assert_array_equal(r,np.argsort(-saved['logits'],axis=1,kind='stable')[:,:20])
        np.testing.assert_array_equal(p,saved['profiles'])
    return x, np.take_along_axis(p,r,1)-p.max(1,keepdims=True), blocks


def training(s):
    assert s in SCENARIOS
    x,d,p,_ = [np.concatenate(items) for items in zip(*(shard(i,'train') for i in SCENARIOS if i!=s))]
    offset = int(np.take_along_axis(p,(d.argmin(1)[:,None]+np.arange(256))%256,1).mean(0).argmax())
    gap = np.take_along_axis(p,ranks(d,offset),1)-p.max(1,keepdims=True)
    return x, gap, offset
