import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from src.isolated_inputs import load_shard, validate_inventory
from src.objective_probe import KINDS, loss
from src.rank_sensitivity import DEST, policies, summarize


def inventory():
    return [dict(split=name, sha256="a"*64, windows=[dict(
        id=i, scenario=36, block=f"36:{i}", inputs=list(range(i*10, i*10+5)),
        target=i*10+8, images=[f"rgb/{i}/{j}.jpg" for j in range(10)])])
        for i, name in enumerate(["train", "val", "calib", "test"])]


@pytest.mark.parametrize("split,purpose", [("test","selection"), ("calib","selection"),
                                           ("val","optimization"), ("train","selection")])
def test_denied_before_open(tmp_path, split, purpose):
    with patch.object(Path, "read_bytes", side_effect=AssertionError("Unexpected read")):
        with pytest.raises(PermissionError):
            load_shard(tmp_path, "bad", split, purpose)


@pytest.mark.parametrize("field", ["block", "images", "target", "inputs"])
def test_identity_collision(field):
    entries = inventory()
    entries[1]["windows"][0][field] = entries[0]["windows"][0][field]
    with pytest.raises(ValueError, match="collision"):
        validate_inventory(entries)


def test_train_shard_only(tmp_path):
    entries = inventory()
    shard = tmp_path / "train.npz"
    np.savez(shard, ids=[0], gps=[[1]], profiles=[[2]], features=[[3]])
    entries[0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
    manifest = json.dumps(entries).encode()
    (tmp_path/"inventory.json").write_bytes(manifest)
    digest = hashlib.sha256(manifest).hexdigest()
    assert load_shard(tmp_path, digest, "train", "optimization")["gps"].item() == 1
    shard.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Digest"):
        load_shard(tmp_path, digest, "train", "optimization")


@pytest.mark.parametrize("kind", KINDS)
def test_objective_probe_gradients(kind):
    logits = torch.zeros(2, 4, requires_grad=True)
    power = torch.tensor([[0.,-2.,-5.,-10.]]*2)
    value = loss(logits, power, kind)
    value.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 0] < 0


def test_rank_sensitivity():
    for _, candidates, chosen in policies(np.zeros((3,256))):
        assert chosen.shape == (3,5)
        assert (chosen[:,:,None] == candidates[:,None,:]).any(2).all()
    frame = pd.read_csv(DEST/"blocks.csv")
    stats = summarize(frame).query("scenario == 'macro'").set_index("policy")
    assert stats.loc["spread20","block_min"] > 0
    assert stats.loc["spread20","success"] > stats.loc["spread40","success"]
    assert stats.loc["spread20","oracle"] < stats.loc["spread40","oracle"]
    assert stats.loc["spread20","delta"] == pytest.approx(.04995192, abs=1e-7)
