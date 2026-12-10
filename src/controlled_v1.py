"""Run python -m src.controlled_v1. Each completed fit is independently resumable."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json
import time
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.dev_controls import training, optimal, SCENARIOS
from src.dev_export import digest, DEST, ROOT
from src.objective_probe import loss

OUT = ROOT/'results/controlled_v1'
KINDS = ('ce','uniform3','soft','pair','ce_pair','listwise')
JOBS = list(product((42,7,13),KINDS,('gps','rgb')))


def criterion(z,p,kind):
    if kind not in ('pair','ce_pair'):
        return loss(z,p,kind)
    valid = p[:,:,None]-p[:,None,:]>3
    penalty = nn.functional.softplus(z[:,None,:]-z[:,:,None])
    pair = ((penalty*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)).mean()
    return pair if kind=='pair' else pair+loss(z,p,'ce')


def network():
    return nn.Sequential(nn.Linear(296,128),nn.ReLU(),nn.Linear(128,20))


def checkpoint(s,seed,kind,arm):
    return OUT/f'{s}_{seed}_{kind}_{arm}.pt'


def freeze():
    files = [ROOT/'src'/f'{name}.py' for name in ('dev_controls','dev_export','controlled_v1',
             'objective_probe','exploratory_beam_objectives','conservative_geometry')]
    files += [ROOT/'paper/CONTROLLED_V1.md',*sorted(DEST.glob('*.sha256'))]
    hashes = {str(f.relative_to(ROOT).as_posix()):digest(f) for f in files}
    path = OUT/'freeze.json'
    if not path.exists():
        path.write_text(json.dumps(hashes,indent=2))
    assert json.loads(path.read_text())==hashes
    return digest(path)


def main():
    OUT.mkdir(exist_ok=True)
    key = freeze()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    start = time.monotonic()
    done = 0
    for s in SCENARIOS:
        a,g,offset = training(s)
        fixed = optimal(g>=-3)
        mean = a.mean(0,dtype='d').astype('f')
        std = a.std(0,dtype='d').clip(1e-6).astype('f')
        x = torch.from_numpy((a-mean)/std).cuda()
        gps = x.clone()
        gps[:,16:] = 0
        p = torch.from_numpy(g).float().cuda()
        for seed,kind,arm in JOBS:
            path = checkpoint(s,seed,kind,arm)
            if path.exists():
                assert torch.load(path,map_location='cpu',weights_only=True)['key']==key
                continue
            torch.manual_seed(seed)
            model = network().cuda()
            opt = torch.optim.AdamW(model.parameters(),lr=.002)
            inputs = gps if arm=='gps' else x
            for epoch in range(6):
                for idx in torch.randperm(len(x),device='cuda').split(1024):
                    opt.zero_grad(set_to_none=True)
                    value = criterion(model(inputs[idx]),p[idx],kind)
                    value.backward()
                    opt.step()
            assert torch.isfinite(value) and all(torch.isfinite(w).all() for w in model.parameters())
            temp = path.with_suffix('.tmp')
            torch.save(dict(key=key,state=model.cpu().state_dict(),mean=torch.from_numpy(mean),
                            std=torch.from_numpy(std),offset=offset,fixed=fixed.tolist(),
                            train_n=len(a),last_batch_loss=value.item()),temp)
            temp.replace(path)
            done += 1
            count = len(list(OUT.glob('*.pt')))
            status = dict(completed=count,total=144,last=path.stem,
                          eta_seconds=round((144-count)*(time.monotonic()-start)/done))
            temp.write_text(json.dumps(status))
            temp.replace(OUT/'progress.json')
            if count%12==0:
                print(status,flush=True)


if __name__=='__main__':
    main()
