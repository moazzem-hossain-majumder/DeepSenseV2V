"""python -m src.rank_sensitivity [--extract] from repository root."""
import argparse
import hashlib

import numpy as np
import pandas as pd

from src.paired_geometry import ROOT, OUT, SEEDS, outcomes, rank

DEST = ROOT / "results/rank_sensitivity"


def policies(scores):
    order = rank(scores)
    for k in (5, 10, 20, 40, 64):
        yield f"spread{k}", order[:, :k], order[:, np.linspace(0, k-1, 5, dtype=int)]
    reverse = 255 - rank(scores[:, ::-1])
    yield "reverse20", reverse[:, :20], reverse[:, [0, 4, 9, 14, 19]]
    for seed in SEEDS:
        shuffled = np.random.default_rng(seed).permuted(order[:, :20], axis=1)
        yield f"shuffle{seed}", order[:, :20], shuffled[:, :5]


def extract():
    baseline = pd.read_csv(OUT / "blocks.csv").query("arm == 'geometry' and seed == 42")
    rows = []
    for s, blocks in baseline.groupby("scenario"):
        path = ROOT / f"results/conservative_v1/stage44/baseline_without{s}_unseen.npz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            power, scores = data["profiles"], data["logits"]
            assert (data["scenarios"] == s).all() and (np.diff(data["indices"]) > 0).all()
        first = rank(scores)[:, :5]
        geo = outcomes(first, power)
        useful = power.max(1, keepdims=True) - power <= 3
        for name, candidates, selected in policies(scores):
            metrics = outcomes(selected, power)
            overlap = (selected[:, :, None] == first[:, None, :]).any(2).sum(1)
            count = np.take_along_axis(useful, candidates, axis=1).sum(1)
            gap = np.abs(selected[:, :, None] - selected[:, None, :])
            distance = np.minimum(gap, 256-gap).sum((1, 2))/20
            gained = metrics["success"] & ~geo["success"]
            lost = geo["success"] & ~metrics["success"]
            metrics.update(overlap=overlap, index_distance=distance, useful_count=count,
                           oracle=count > 0, gained=gained, lost=lost,
                           gained_same_panel=gained & (selected//64 == first[:, :1]//64).all(1))
            start = 0
            for block in blocks.itertuples():
                ix = slice(start, start+block.n)
                start += block.n
                for key in ("success", "hit", "loss_db"):
                    np.testing.assert_allclose(geo[key][ix].mean(), getattr(block, key))
                rows.append(dict(policy=name, scenario=s, block=block.block, n=block.n,
                                 sha256=digest, **{k: v[ix].mean() for k,v in metrics.items()}))
            assert start == len(power)
    return pd.DataFrame(rows)


def summarize(frame):
    records = []
    for policy, group in frame.groupby("policy"):
        assert len(group) == group.block.nunique() == 11 and group.n.sum() == 16643
        rng = np.random.default_rng(218)
        draws = np.zeros(4000)
        means, omissions = [], []
        for s, part in group.groupby("scenario"):
            n = part.n.to_numpy()
            delta = (part.gained - part.lost).to_numpy()
            idx = rng.integers(len(n), size=(4000,len(n)))
            draws += (delta*n)[idx].sum(1)/n[idx].sum(1)/4
            mean = np.average(delta, weights=n)
            omissions.extend(((delta*n).sum()-delta*n)/(n.sum()-n)-mean)
            stats = {k:np.average(part[k], weights=n) for k in group.columns[5:]}
            means.append(stats)
            records.append(dict(policy=policy, scenario=str(s), delta=mean, **stats))
        macro = pd.DataFrame(means).mean()
        delta = macro.gained - macro.lost
        drop_s = (4*delta - np.array([x["gained"]-x["lost"] for x in means]))/3
        drop_b = delta + np.array(omissions)/4
        records.append(dict(policy=policy, scenario="macro", delta=delta,
                            lower=np.quantile(draws,.025), upper=np.quantile(draws,.975),
                            block_min=drop_b.min(), block_max=drop_b.max(),
                            scenario_min=drop_s.min(), scenario_max=drop_s.max(), **macro))
    return pd.DataFrame(records)


def plot(summary):
    import matplotlib.pyplot as plt
    macro = summary.query("scenario == 'macro'").set_index("policy")
    widths = [5, 10, 20, 40, 64]
    rates = macro.loc[[f"spread{k}" for k in widths]]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for field, label, marker in [("oracle","Eligible set ceiling","o"),
                                 ("success","Five spread ranks","s"), ("hit","Exact hit","^")]:
        ax.plot(widths, 100*rates[field], marker=marker, label=label)
    ax.set(ylim=(0,100), xticks=widths, xlabel="Eligible GPS ranks",
           ylabel="Equal-scenario rate (%)", title="Excluded-scenario validation • five selected beams")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1.09), ncol=3, fontsize=9)
    fig.savefig(DEST/"width.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    blocks = extract() if args.extract else pd.read_csv(DEST/"blocks.csv")
    summary = summarize(blocks)
    if args.extract:
        DEST.mkdir(exist_ok=True)
        blocks.to_csv(DEST/"blocks.csv", index=False)
        summary.to_csv(DEST/"summary.csv", index=False)
    else:
        pd.testing.assert_frame_equal(summary, pd.read_csv(DEST/"summary.csv"), atol=1e-10)
    plot(summary)
    print(summary.query("scenario == 'macro'").round(5).to_string(index=False))
