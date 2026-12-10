"""Reconstruct only the chronological development prefix from recorded split counts."""
import hashlib
import io
import json
import mmap
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.publication_plan import ROOT

DEST = ROOT / "data/processed/isolated_v1"
BASE = ROOT / "results/conservative_v1/stage44"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_power(item):
    folder, paths = item
    pieces = []
    for panel, name in enumerate(paths, 1):
        if not name.startswith(f"unit1/pwr{panel}/") or ".." in name:
            raise ValueError(name)
        values = np.fromstring((folder / name).read_bytes(), sep=" ")
        assert len(values) == 64 and np.isfinite(values).all()
        pieces.append(values)
    return 10*np.log10(np.maximum(np.concatenate(pieces), 1e-12))


def export(s):
    counts = json.loads((ROOT/"results/split_identity_v1/evidence.json").read_text())["scenarios"][str(s)]["windows"]
    cache = ROOT/"data/processed/swin_comparison_v1"
    receipt = json.loads((cache/f"s{s}.json").read_text())
    nseq, remainder = divmod(counts["train"]+counts["val"], 187)
    assert remainder == 0 and receipt["done"] == 195*nseq
    folder = ROOT/f"data/raw/scenario{s}"
    with (folder/f"scenario{s}.csv").open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as source:
            prefix = b"".join(source.readline() for _ in range(1+200*nseq))
    df = pd.read_csv(io.BytesIO(prefix))
    assert len(df) == nseq*200 and df.groupby("seq_index").size().eq(200).all()
    ids = df.abs_index.to_numpy()
    blocks = np.cumsum(np.r_[0, np.diff(ids)>25])
    starts = (np.arange(nseq)[:,None]*200 + np.arange(187)).ravel()
    x = starts[:,None] + np.arange(0,10,2)
    y = starts+13
    assert np.all(ids[y]-ids[starts] == 13) and np.all(np.diff(ids)>0)
    assert np.all(df.seq_index.to_numpy()[y] == df.seq_index.to_numpy()[starts])
    times = pd.to_timedelta(df.timestamp.str.replace("-",":",regex=False)).dt.total_seconds().to_numpy()
    assert np.all(np.diff(times.reshape(-1,200),axis=1)>0)
    cut = counts["train"]
    assert blocks[y[cut-1]] < blocks[starts[cut]]
    images = df[["unit1_rgb5","unit1_rgb6"]].to_numpy()
    assert not set(images[x[:cut]].ravel()) & set(images[x[cut:]].ravel())
    coords = df[[f"unit{u}_gps1_{k}" for u in (1,2) for k in ("lat","lon","hdop")]].to_numpy()
    features = np.load(cache/f"s{s}.npy",mmap_mode="r")
    assert digest(cache/f"s{s}.npy") == receipt["sha256"]
    assert len(np.unique(x)) == receipt["done"]
    for split, section in [("val",slice(cut,None)), ("train",slice(None,cut))]:
        path = DEST/f"{split}_{s}.npz"
        if path.exists() and path.with_suffix(".sha256").exists():
            assert digest(path) == path.with_suffix(".sha256").read_text()
            continue
        ix, target = x[section], y[section]
        if split == "val":
            with np.load(BASE/f"baseline_without{s}_unseen.npz") as saved:
                power = saved["profiles"]
                assert len(power) == len(target)
                for i in [0,len(target)//2,len(target)-1]:
                    paths = [df[f"unit1_pwr{j}"].iloc[target[i]] for j in range(1,5)]
                    np.testing.assert_allclose(read_power((folder,paths)),power[i],atol=1e-4)
        else:
            paths = df[[f"unit1_pwr{i}" for i in range(1,5)]].to_numpy()[target]
            with ThreadPoolExecutor(8) as pool:
                power = np.array(list(pool.map(read_power, ((folder,p) for p in paths))),dtype=np.float32)
        np.testing.assert_array_equal(power.argmax(1), df["unit1_overall-beam"].to_numpy()[target])
        frames, inverse = np.unique(ix,return_inverse=True)
        visual = features[frames].astype(np.float32).mean(1)
        assert np.isfinite(visual).all() and np.all(np.linalg.norm(visual,axis=1)>0)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez(f, gps=coords[ix], times=times[ix], profiles=power, blocks=blocks[target],
                     rows=ids[ix], targets=ids[target], features=visual[inverse.reshape(ix.shape)].mean(1),
                     prefix_hash=hashlib.sha256(prefix).hexdigest(), feature_hash=receipt["sha256"],
                     image_ids=np.array([hashlib.sha256(str(name).encode()).hexdigest() for name in images[frames].ravel()]))
        temp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))
        print(split,s,len(target),digest(path),flush=True)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    for scenario in range(36,40):
        export(scenario)
