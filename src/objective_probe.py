"""Run with python -m src.objective_probe. Training memorization diagnostic only."""
import hashlib
import io
import json
import platform
import sys
from importlib.metadata import distributions

import numpy as np
import torch
from torch import nn

from src.exploratory_beam_objectives import objective
from src.isolated_inputs import checked_bytes
from src.publication_plan import ROOT

SOURCE = ROOT / "results/mechanism_v1/stage117"
DEST = ROOT / "results/objective_probe"
RECEIPT = "8ca2f62bd718763e79bc3228a8f516aab4a26eeca144148881411f3fca0a2aae"
KINDS = ("ce", "soft", "pair", "ce_pair", "listwise")


def loss(z, power, kind):
    if kind == "listwise":
        useful = power >= power.amax(1, keepdim=True) - 3
        return (z.logsumexp(1) - z.masked_fill(~useful, -torch.inf).logsumexp(1)).mean()
    return objective(z, power, kind)


def load_training_sample():
    receipt = json.loads(checked_bytes(SOURCE / "sample.json", RECEIPT))
    raw = checked_bytes(SOURCE / "sample.npz", receipt["sample_sha256"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        np.testing.assert_array_equal(data["indices"], receipt["indices"])
        x, prior, candidates, power = [torch.from_numpy(data[k]) for k in
                                       ("descriptors", "prior", "candidates", "power")]
    assert x.shape == (16, 20, 569) and torch.isfinite(x).all()
    target = power.gather(1, candidates)
    gap = power.amax(1) - target.amax(1)
    assert (gap <= 3).all() and (power.amax(1) - target[:, :5].amax(1) > 3).all()
    return x, prior, target, power.amax(1), receipt["sample_sha256"]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, prior, target, maximum, digest = load_training_sample()
    config = dict(sample=digest, receipt=RECEIPT, seeds=[42, 7, 13], steps=50,
                  lr=.001, objectives=KINDS, python=sys.version, platform=platform.platform(),
                  packages={d.name:d.version for d in distributions() if d.name},
                  source={p:hashlib.sha256((ROOT/"src"/p).read_bytes()).hexdigest()
                          for p in ("objective_probe.py", "exploratory_beam_objectives.py", "isolated_inputs.py")})
    encoded = json.dumps(config, sort_keys=True, indent=2)
    DEST.mkdir(exist_ok=True)
    manifest = DEST/"manifest.json"
    if not manifest.exists():
        with manifest.open("x") as stream:
            stream.write(encoded)
    if manifest.read_text() != encoded:
        raise ValueError("Use a new output version for changed configuration")
    records = []
    for seed in config["seeds"]:
        for vision in (False, True):
            inputs = x.clone()
            if not vision:
                inputs[:, :, 53:565] = 0
            for kind in KINDS:
                torch.manual_seed(seed)
                head = nn.Sequential(nn.Linear(569,128), nn.GELU(), nn.Linear(128,1))
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
                opt = torch.optim.AdamW(head.parameters(), lr=config["lr"], weight_decay=0)
                for step in range(config["steps"]):
                    opt.zero_grad()
                    value = loss(prior + head(inputs).squeeze(-1), target, kind)
                    if step == 0:
                        initial = value.item()
                    value.backward()
                    nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
                    opt.step()
                with torch.no_grad():
                    logits = prior + head(inputs).squeeze(-1)
                    final = loss(logits, target, kind).item()
                    best = target.gather(1, logits.argsort(dim=1, descending=True, stable=True)[:, :5]).amax(1)
                    fitted = (maximum-best <= 3).reshape(4,4).sum(1).tolist()
                state = hashlib.sha256(b"".join(v.numpy().tobytes() for v in head.state_dict().values()))
                records.append(dict(seed=seed, vision=vision, objective=kind, start=initial, end=final,
                                    recovered_by_scenario=fitted, weights_sha256=state.hexdigest()))
                print(seed, vision, kind, round(initial,4), round(final,4), sum(fitted))
    result = DEST/"training_fit.json"
    if result.exists():
        assert json.loads(result.read_text()) == records
    else:
        temp = result.with_suffix(".tmp")
        temp.write_text(json.dumps(records, indent=2))
        temp.replace(result)


if __name__ == "__main__":
    main()
