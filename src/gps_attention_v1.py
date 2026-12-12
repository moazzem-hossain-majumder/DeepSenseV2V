"""Fixed-budget GPS-only component comparisons. Never load validation powers."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src import trajectory_v1 as tr

c = tr.c
OUT = c.ROOT/'results/robust_swap_v1'


def tokens(g):
    delta = g[:,:,3:5]-g[:,:,:2]
    motion = g[:,-1,:2]-g[:,0,:2]
    scale = np.column_stack((np.ones(len(g)),np.cos(np.radians(g[:,-1,0]))))
    delta = delta*scale[:,None]*111195
    u = motion*scale
    u /= np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-12)
    u[np.linalg.norm(u,axis=1)<.5] = [1,0]
    return np.stack(((delta*u[:,None]).sum(2),delta[:,:,1]*u[:,0,None]-delta[:,:,0]*u[:,1,None]),2).astype('f')


def pair_loss(z,p):
    ids = p.topk(16,1).indices
    mask = p.gather(1,ids)[:,:,None]-p[:,None,:]>=1
    diff = z[:,None,:]-z.gather(1,ids)[:,:,None]
    return (F.softplus(diff)*mask).sum()/mask.sum().clamp_min(1)


class Position(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(2,512)
        self.time = nn.Parameter(torch.randn(1,9,512)*.02)
        self.layers = nn.Sequential(*(nn.TransformerEncoderLayer(512,8,2048,batch_first=True) for _ in range(6)))
        self.head = nn.Sequential(nn.Linear(512,512),nn.LayerNorm(512),nn.ReLU(),
                                  nn.Linear(512,256),nn.LayerNorm(256),nn.ReLU(),nn.Linear(256,256))

    def forward(self,x):
        return self.head(self.layers(self.embed(x)+self.time)[:,-1])


def fit(x,p,q,rank):
    torch.manual_seed(218)
    net = Position().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0001,fused=True)
    losses = []
    for epoch in range(4):
        log = []
        for j in torch.randperm(len(x),device='cuda').split(256):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z = net(x[j]).float()
            loss = F.cross_entropy(z,p[j].argmax(1))
            if rank:
                loss = loss+pair_loss(z,p[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append(loss.detach()*len(j))
        losses.append(float(torch.stack(log).sum()/len(x)))
        print(epoch+1,losses[-1],flush=True)
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(v) for v in q.split(256)])
        assert torch.isfinite(logits).all()
        return logits.topk(5,1).indices.cpu().numpy(),losses


def main():
    OUT.mkdir(exist_ok=True)
    for s in c.SCENARIOS:
        parts = []
        for i in c.SCENARIOS:
            if i!=s:
                ix,g,_ = tr.histories(*tr.raw(i),9)
                parts.append((tokens(g),c.train(i)[2][ix]))
        x,p = [torch.tensor(np.concatenate(a),device='cuda',dtype=torch.float32) for a in zip(*parts)]
        path = c.DEST/f'val_{s}.npz'
        assert c.digest(path)==path.with_suffix('.sha256').read_text()
        with np.load(path) as f:
            ix,g,_ = tr.histories(f['gps'],f['times'],f['rows'],9)
        q = torch.tensor(tokens(g),device='cuda')
        mu,sigma = x.mean(0),x.std(0).clamp_min(1e-6)
        for name in ['ce','rank']:
            out = OUT/f'{name}{s}.npz'
            print(s,name,flush=True)
            with np.load(tr.OUT/f'choices{s}.npz') as f:
                picks = f['shift_9'].copy()
            picks[ix],loss = fit((x-mu)/sigma,p,(q-mu)/sigma,name=='rank')
            np.savez(out,picks=picks)
            out.with_suffix('.json').write_text(json.dumps(dict(loss=loss,sha256=c.digest(out),
                source=c.digest(c.ROOT/'src/gps_attention_v1.py'),n=len(x))))


if __name__=='__main__':
    main()
