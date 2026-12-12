"""Training-only early stopping, out-of-scenario development predictions."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.gps_attention_v1 import Position, pair_loss, tokens, tr, c

OUT = c.ROOT / 'results/review_v2'
CACHE = c.ROOT / 'data/processed/review_v2'
SEEDS = (218, 42, 7)


def split_blocks(blocks):
    # Hold back whole trailing training blocks until at least 10% of rows.
    ids, n = np.unique(blocks, return_counts=True)
    k = 1 + np.searchsorted(n[::-1].cumsum(), len(blocks)*.1)
    assert k < len(ids)
    return np.isin(blocks, ids[-k:])


def inputs(s):
    parts = []
    for i in c.SCENARIOS:
        if i == s:
            continue
        ix, g, _ = tr.histories(*tr.raw(i), 9)
        with np.load(c.DEST/f'train_{i}.npz') as data:
            mask = split_blocks(data['blocks'][ix])
        parts.append((tokens(g), c.train(i)[2][ix], mask))
    x, p, mask = [torch.as_tensor(np.concatenate(a), device='cuda') for a in zip(*parts)]
    path = c.DEST/f'val_{s}.npz'
    assert c.digest(path) == path.with_suffix('.sha256').read_text()
    with np.load(path) as f:
        ix, g, _ = tr.histories(f['gps'], f['times'], f['rows'], 9)
    q = torch.tensor(tokens(g), device='cuda')
    x, p = x.float(), p.float()
    mu, sd = x[~mask].mean(0), x[~mask].std(0).clamp_min(1e-6)
    x = (x-mu)/sd
    return x[~mask], p[~mask], x[mask], p[mask], (q-mu)/sd, ix, mu, sd


def fit(data, seed, arm, name):
    x, p, dev, target, q, ix, mu, sd = data
    torch.manual_seed(seed)
    net = Position().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0001, fused=True)
    best, step, log = np.inf, 0, []
    model = CACHE/f'{name}.pt'

    def loss(a, b):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = net(a).float()
        value = F.cross_entropy(z, b.argmax(1))
        return value + pair_loss(z, b) if arm == 'rank' else value

    start = time.monotonic()
    for epoch in range(1, 31):
        net.train()
        train = []
        for j in torch.randperm(len(x), device='cuda').split(512):
            opt.zero_grad(set_to_none=True)
            value = loss(x[j], p[j])
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            train.append(value.detach()*len(j))
        net.eval()
        with torch.no_grad():
            val = float(sum(loss(a, b)*len(a) for a,b in
                            zip(dev.split(512), target.split(512)))/len(dev))
        assert np.isfinite(val)
        log.append([float(sum(train)/len(x)), val])
        if val < best - .001:
            best, step = val, epoch
            torch.save(dict(weights=net.state_dict(), mu=mu, sd=sd), model)
        print(name, epoch, log[-1], step, round(time.monotonic()-start, 1), flush=True)
        if epoch-step >= 3:
            break
    net.load_state_dict(torch.load(model, weights_only=True)['weights'])
    with torch.inference_mode():
        logits = torch.cat([net(v) for v in q.split(256)])
        assert torch.isfinite(logits).all()
        ids = logits.topk(5, 1).indices.cpu().numpy()
    return ids, dict(seed=seed, arm=arm, train=len(x), inner=len(dev), best=step,
                     history=log, stopped=epoch-step >= 3, params=sum(v.numel() for v in net.parameters()),
                     gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    source = c.digest(Path(__file__))
    for s in c.SCENARIOS:
        data = inputs(s)
        for seed in SEEDS:
            for arm in ('ce', 'rank'):
                name = f'{arm}_{s}_{seed}'
                receipt, dest = OUT/f'{name}.json', CACHE/f'{name}.npz'
                if receipt.exists():
                    r = json.loads(receipt.read_text())
                    assert r['source'] == source and r['sha256'] == c.digest(dest)
                    continue
                ids, record = fit(data, seed, arm, name)
                with np.load(tr.OUT/f'choices{s}.npz') as f:
                    picks = f['shift_9'].copy()
                picks[data[5]] = ids
                np.savez(dest, picks=picks)
                record.update(source=source, sha256=c.digest(dest), scenario=s)
                receipt.write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
