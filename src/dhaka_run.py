"""Run synthetic forecasts with the original sklearn checkpoints and CUDA swaps."""
import json
import time
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.dhaka_channel import ROOT, ROUTES, CASES, OUT, T, HISTORY, TARGET, track, power, observations, geometry
from src.constrained_power import library, SEEDS, c, F14
from src.power_neighbors import features
from src import trajectory_v1 as tr
from src.locked_eval_v1 import (compute_base_gps_inputs, features_b64, predict_f11_components,
    predict_f14_components, decode_f14, F11_OUT)
from src.robust_swap_v1 import optimize

CACHE = ROOT/'data/processed/dhaka_v2'


def guard(cost,base):
    rows = torch.arange(len(base),device=base.device)
    old = cost.gather(2,base[:,None].expand(-1,cost.shape[1],-1))
    before = old.amin(2,keepdim=True)
    out = base.clone()
    best = torch.zeros(len(base),device=base.device,dtype=torch.double)
    for slot in range(5):
        keep = old[:,:,[j for j in range(5) if j!=slot]].amin(2,keepdim=True)
        new = torch.minimum(cost,keep)
        veto = (((new>3)&(before<=3))|((new>10)&(before<=10))).any(1)
        delta = (before.clamp_max(15)-new.clamp_max(15)).mean(1,dtype=torch.double)
        score = (.98*delta-.30).masked_fill(veto,-torch.inf)
        score.scatter_(1,base,-torch.inf)
        val,j = score.max(1)
        proposal = base.clone()
        proposal[rows,slot] = j
        out = torch.where((val>best)[:,None],proposal,out)
        best = torch.maximum(val,best)
    return out


def load(folder,name,receipt):
    path = folder/(name+'.joblib')
    meta = json.loads(path.with_suffix('.json').read_text())
    assert c.digest(path)==meta['sha256']
    receipt[str(path.relative_to(ROOT).as_posix())] = meta['sha256']
    return meta,joblib.load(path)


def predict(s,g,receipt):
    name = f'fold{s}'
    ca = json.loads((tr.PRIOR/(name+'.json')).read_text())
    _,model = load(tr.OUT,name+'_9',receipt)
    meta11,m11 = load(F11_OUT,name,receipt)
    meta,m14 = load(F14,name,receipt)
    assert meta11['anchors']==meta['anchors']
    offset,scaler,search,cost = library(s)
    assert ca['offset']==offset
    t = np.broadcast_to(T[HISTORY[0]],g.shape[:2])
    *_,x,order,_ = compute_base_gps_inputs(g[:,-5:],t[:,-5:],offset,ca['base'])
    extra,shift = tr.trajectory(g,t)
    x = np.column_stack((x,extra)).astype('f')
    options = tr.menu(order,ca['base'],shift)
    j = c.choose(model['shift'].predict(x),ca['matched_threshold'])
    gps = options[np.arange(len(g)),j]
    z = features_b64(x,order,gps)
    cfg = (meta['representative'],*[meta['config'][k] for k in ('w_db','lam','gate_kind','gate_thr','tau')])
    picks = []
    for sd in SEEDS:
        binary = predict_f11_components(m11['seed_models'][sd],z)
        db = predict_f14_components(m14['seed_models'][sd],z)
        picks.append(decode_f14(binary,db,cfg,order.astype('uint8'),gps,meta11['anchors']))
    base = np.stack(picks)
    nbr = search.kneighbors(scaler.transform(features(x,order)),return_distance=False)
    unique,inv = np.unique(np.column_stack((np.tile(np.arange(len(g)),len(SEEDS)),base.reshape(-1,5))),
                           axis=0,return_inverse=True)
    gpu = torch.as_tensor(cost,device='cuda')
    swapped = []
    for batch in np.array_split(unique,1+len(unique)//256):
        local = gpu[torch.as_tensor(nbr[batch[:,0]],device='cuda')]
        ids = torch.as_tensor(batch[:,1:],device='cuda')
        out = guard(local,ids).cpu().numpy()
        if not swapped:
            np.testing.assert_array_equal(out[:32],optimize(local[:32].cpu().numpy(),batch[:32,1:])['robust'])
        swapped.append(out)
    return gps,base,np.concatenate(swapped)[inv.ravel()].reshape(base.shape)


@threadpool_limits.wrap(limits=2)
def main():
    start = time.monotonic()
    assert torch.cuda.is_available()
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    tracks = [track(k,j) for k in ROUTES for j in range(8)]
    sigmas = sorted(set(v[0] for v in CASES.values()))
    g = np.concatenate([observations(a,sigma) for sigma in sigmas for a in tracks])
    receipt = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,seeds=SEEDS,
                   sigmas=sigmas,models={},artifacts={},sources={})
    for f in ['paper/DHAKA_V2.md','paper/dhaka_routes_v2.json','src/dhaka_channel.py','src/dhaka_run.py']:
        receipt['sources'][f] = c.digest(ROOT/f)
    def save(name,**arrays):
        path = CACHE/(name+'.npz')
        np.savez(path,**arrays)
        receipt['artifacts'][name] = c.digest(path)
    save('inputs',gps=g,geometry=geometry(g))
    for s in c.SCENARIOS:
        gps,f14,robust = predict(s,g,receipt['models'])
        save(f'fold{s}',gps=gps,f14=f14,robust=robust)
        print('Frozen predictions',s,round(time.monotonic()-start),flush=True)
    # No channel labels enter the inference path.
    for case in CASES:
        y = power(tracks,case,'cuda')
        assert np.isfinite(y).all()
        if case in ('direct','combined'):
            np.testing.assert_allclose(y[:2],power(tracks[:2],case,'cpu'),rtol=0,atol=1e-7)
        save(case,power_dbm=y)
    receipt['seconds'] = round(time.monotonic()-start,2)
    receipt['peak_gpu_mib'] = round(torch.cuda.max_memory_allocated()/2**20,1)
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print('Finished',receipt['seconds'],flush=True)


if __name__=='__main__':
    main()
