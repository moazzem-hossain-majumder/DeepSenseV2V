"""Exploratory training objectives. Supply training profiles and a calibrated adjacency map."""
import torch
from torch.nn import functional as F

def objective(logits, powers_db, kind, neighbors=None):
    z, p = logits.float(), powers_db.detach().float()
    best = p.argmax(dim=1)
    if kind == "ce":
        return F.cross_entropy(z, best)
    gap = p.amax(dim=1, keepdim=True) - p
    if kind == "ce_pair":
        return F.cross_entropy(z, best) + objective(z, p, "pair")
    if kind == "uniform3":
        eligible = (gap <= 3).float()
        target = eligible / eligible.sum(dim=1, keepdim=True)
    elif kind == "soft":
        target = F.softmax(-gap / 3, dim=1)
    elif kind == "neighbor":
        if neighbors is None or neighbors.shape != (z.size(1), z.size(1)) or neighbors.dtype != torch.bool:
            raise ValueError("Supply a verified Boolean codebook adjacency matrix with self edges")
        if not neighbors.diagonal().all():
            raise ValueError("Missing self edges")
        allowed = neighbors[best] & (gap <= 3)
        target = allowed.float() / allowed.sum(dim=1, keepdim=True)
    elif kind == "pair":
        # Exhaustive ordered pairs; no sampling variance or arbitrary negative mining.
        losses = []
        for zz, pp in zip(z, p):
            valid = pp[:, None] - pp[None, :] > 3
            penalty = F.softplus(zz[None, :] - zz[:, None])
            losses.append((penalty * valid).sum() / valid.sum().clamp_min(1))
        return torch.stack(losses).mean()
    else:
        raise ValueError(kind)
    return -(target * F.log_softmax(z, dim=1)).sum(dim=1).mean()
