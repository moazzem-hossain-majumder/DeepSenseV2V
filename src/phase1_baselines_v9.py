"""Phase 1: Fair RF+GPS hybrid baselines and physically consistent 4-panel particle filters.

Fixes two baseline defects identified in the v8 review without modifying any frozen v8 artifacts:
1. Feeds `menu_conditional` (instead of the weaker `conditional` lookup) as the GPS guide
   into `fixed_mix` and `hybrid` across lags L in {1, 5, 24}.
2. Replaces circular 0..255 wrapping across panel edges in the particle filter with a
   physically consistent 4-panel likelihood and transition kernel, tested both pure-RF
   (`panel_particle_rf`) and GPS-assisted (`panel_particle_gps` using `menu_conditional`).
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.feedback_v8 import CACHE as V8_CACHE, SC, SEEDS, load
from src.replay_v8 import local, merge, metrics, summarize
from src.review_replay import deficit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase1_v9"
LAGS = (1, 5, 24)
MET = ["hit", "loss", "severe", "score"]

V8_REF_BASES = (
    "menu_raw",
    "menu_conditional",
    "conditional",
    "exchange",
    "joint",
    "cold1",
    "cold5",
    "cold24",
    "warm1",
    "warm5",
    "warm24",
    "particle1",
    "particle5",
    "particle24",
    "fixed_mix1",
    "fixed_mix5",
    "fixed_mix24",
    "hybrid1",
    "hybrid5",
    "hybrid24",
)


def track_v9(d, lag, init, mode, k=5, guide=None, *, return_point=False):
    """Strictly causal 5-probe tracker across 186/187-row sequences.

    At t < lag, probes `init[:k]` (cold-start, no future sweep access).
    At t >= lag, observes only the k probed beams at `t - lag`.
    """
    if return_point and (mode not in ("hybrid", "fixed_mix") or lag > 27):
        raise ValueError("Persistence requires delayed observations at every scored decision")
    point = np.full(len(d["p"]), -1, dtype=int) if return_point else None
    p = d["p"]
    picks = np.tile(np.asarray(init[:k], dtype=int), (len(p), 1))
    rng = np.random.default_rng(218)
    is_particle = mode in ("panel_particle_rf", "panel_particle_gps")
    if is_particle:
        particles = np.empty((len(p), 128), dtype=np.int16)

    for t in range(187):
        ids = d["starts"][d["lengths"] > t] + t
        if len(ids) == 0:
            continue
        if t < lag:
            if is_particle:
                particles[ids] = rng.integers(0, 256, size=(len(ids), 128), dtype=np.int16)
            continue

        last = ids - lag
        prev = picks[last]
        obs = np.take_along_axis(p[last], prev, axis=1)
        w = prev[np.arange(len(ids)), obs.argmax(1)]

        if return_point:
            # Last observed winner, independent of the storage order of the next set.
            point[ids] = w
        if is_particle:
            a = particles[last]
            pa = a[:, :, None] // 64
            pb = prev[:, None, :] // 64
            dist_in_panel = np.abs((a[:, :, None] % 64) - (prev[:, None, :] % 64))
            gain = np.exp((obs - obs.max(1, keepdims=True)) / 3.0)
            within = np.where(pa == pb, np.exp(-(dist_in_panel ** 2) / 18.0), 0.0)
            likelihood = 0.02 + (within * gain[:, None, :]).sum(2)

            j = None
            if mode == "panel_particle_gps" and t >= 27:
                j = np.searchsorted(d["ix"], ids)
                assert (d["ix"][j] == ids).all()

            cand = np.empty((len(ids), k), dtype=int)
            for i, row in enumerate(ids):
                pr = likelihood[i] / likelihood[i].sum()
                sample = rng.choice(a[i], size=128, p=pr).astype(int)

                # 80% (102 particles): within-panel rounded Gaussian step clipped to [0, 63].
                pan = sample[:102] // 64
                idx_in = np.clip(
                    (sample[:102] % 64) + np.rint(rng.normal(0.0, 2.5, size=102)).astype(int),
                    0,
                    63,
                )
                sample[:102] = pan * 64 + idx_in

                # 10% (13 particles): inter-panel jump preserving within-panel index.
                step = rng.integers(1, 4, size=13)
                sample[102:115] = ((sample[102:115] // 64 + step) % 4) * 64 + (sample[102:115] % 64)

                # 10% (13 particles): uniform exploration or GPS-guided exploration.
                if j is not None:
                    sample[115:] = rng.choice(guide[j[i]], size=13)
                else:
                    sample[115:] = rng.integers(0, 256, size=13)

                particles[row] = sample
                cand[i] = np.argsort(-np.bincount(sample, minlength=256), kind="stable")[:k]
        elif mode in ("hybrid", "fixed_mix"):
            cand = local(w, k)
            if t >= 27:
                j = np.searchsorted(d["ix"], ids)
                assert (d["ix"][j] == ids).all()
                weak = (obs.max(1) - np.median(obs, axis=1)) < 1.0
                use = d["uncertain"][j] | weak
                mix3 = merge(local(w, 3), guide[j], k)
                mix1 = merge(w[:, None], guide[j], k)
                cand = mix3 if mode == "fixed_mix" else np.where(use[:, None], mix3, mix1)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        picks[ids] = cand

    scored = picks[d["ix"]]
    if return_point:
        pred = point[d["ix"]]
        assert (pred >= 0).all() and (scored == pred[:, None]).any(axis=1).all()
        return scored, pred
    return scored


def evaluate_scenario(s, split):
    """Load cached v8 references and run v9 Phase-1 baselines for one scenario and split."""
    d = load(s, split)
    default = joblib.load(V8_CACHE / f"fold{s}.joblib")[0]

    outputs = {}
    with np.load(V8_CACHE / f"{split}_{s}.npz") as f:
        for base in V8_REF_BASES:
            if base in ("exchange", "joint"):
                for seed in SEEDS:
                    outputs[(base, seed)] = f[f"{base}_{seed}"]
            else:
                outputs[(base, 0)] = f[f"{base}_0"]

    guide = outputs[("menu_conditional", 0)]
    for lag in LAGS:
        outputs[(f"menu_fixed_mix{lag}", 0)] = track_v9(d, lag, default, "fixed_mix", guide=guide)
        outputs[(f"menu_hybrid{lag}", 0)] = track_v9(d, lag, default, "hybrid", guide=guide)
        outputs[(f"panel_particle_rf{lag}", 0)] = track_v9(d, lag, default, "panel_particle_rf")
        outputs[(f"panel_particle_gps{lag}", 0)] = track_v9(d, lag, default, "panel_particle_gps", guide=guide)

    p = d["power"]
    groups = [
        ("all", np.ones(len(p), dtype=bool)),
        ("slow", d["speed"] < 0.5),
        ("mid", (d["speed"] >= 0.5) & (d["speed"] < 3.0)),
        ("moving", d["speed"] >= 3.0),
        ("crossing", d["change"]),
    ]

    rows = []
    for (method, seed), ids in outputs.items():
        assert ids.shape == (len(p), 5)
        assert (ids >= 0).all() and (ids < 256).all()
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        gap = deficit(p, ids)
        for group_name, mask_group in groups:
            for block in np.unique(d["b"][mask_group]):
                mask = mask_group & (d["b"] == block)
                rows.append(
                    dict(
                        s=s,
                        block=block,
                        group=group_name,
                        method=method,
                        seed=seed,
                        n=int(mask.sum()),
                        **metrics(gap[mask]),
                    )
                )
    return pd.DataFrame(rows)


def paired_bootstrap(raw):
    """Compute 4,000-draw within-scenario paired block-bootstrap 95% CIs."""
    rng = np.random.default_rng(218)
    refs = [
        "menu_conditional",
        "fixed_mix1",
        "fixed_mix5",
        "fixed_mix24",
        "hybrid1",
        "hybrid5",
        "hybrid24",
        "particle1",
        "particle5",
        "particle24",
    ]
    rows = []
    for key, part in raw.groupby("group"):
        frame = part.groupby(["s", "block", "n", "method"])[MET].mean().unstack()
        assert not frame.isnull().any().any()
        point, draws = [], []
        for _, g in frame.groupby(level=0):
            n = g.index.get_level_values("n").to_numpy()
            point.append(n @ g.to_numpy() / n.sum())
            j = rng.integers(len(n), size=(4000, len(n)))
            w = (j[:, :, None] == np.arange(len(n))).sum(1) * n
            draws.append(w @ g.to_numpy() / w.sum(1, keepdims=True))
        p = pd.Series(np.mean(point, 0), index=frame.columns)
        boot = pd.DataFrame(np.mean(draws, 0), columns=frame.columns)
        for m in MET:
            for ref in refs:
                diff = p[m] - p[m][ref]
                lo, hi = np.percentile(boot[m].sub(boot[m][ref], axis=0), [2.5, 97.5], axis=0)
                for i, (name, val) in enumerate(diff.items()):
                    rows.append(
                        dict(
                            group=key,
                            metric=m,
                            ref=ref,
                            method=name,
                            delta=float(val),
                            low=float(lo[i]),
                            high=float(hi[i]),
                        )
                    )
    return pd.DataFrame(rows)


def run_split(split):
    frames = [evaluate_scenario(s, split) for s in SC]
    raw = pd.concat(frames, ignore_index=True)
    sc, avg = summarize(raw)
    return raw, sc, avg


def format_report(test_avg):
    """Return formatted coverage / loss comparison across the five test speed groups."""
    methods = [
        "menu_raw",
        "conditional",
        "menu_conditional",
        "exchange",
        "joint",
        "cold1",
        "particle1",
        "panel_particle_rf1",
        "panel_particle_gps1",
        "fixed_mix1",
        "menu_fixed_mix1",
        "hybrid1",
        "menu_hybrid1",
        "cold5",
        "particle5",
        "panel_particle_rf5",
        "panel_particle_gps5",
        "fixed_mix5",
        "menu_fixed_mix5",
        "hybrid5",
        "menu_hybrid5",
        "cold24",
        "particle24",
        "panel_particle_rf24",
        "panel_particle_gps24",
        "fixed_mix24",
        "menu_fixed_mix24",
        "hybrid24",
        "menu_hybrid24",
    ]
    groups = ["all", "slow", "mid", "moving", "crossing"]
    hit = test_avg["hit"].unstack(0).reindex(index=methods, columns=groups)
    loss = test_avg["loss"].unstack(0).reindex(index=methods, columns=groups)
    table = pd.DataFrame(index=methods)
    for g in groups:
        table[f"{g}_cov%"] = hit[g].round(2)
        table[f"{g}_loss_dB"] = loss[g].round(3)
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, train_avg = run_split("train")
    test_raw, test_sc, test_avg = run_split("test")
    paired = paired_bootstrap(test_raw)

    train_avg.to_csv(OUT / "train_summary.csv")
    test_avg.to_csv(OUT / "test_summary.csv")
    test_sc.to_csv(OUT / "test_scenario.csv")
    test_raw.to_csv(OUT / "test_blocks.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("=== Phase 1 Fair Baselines: Test Coverage (%) & Mean Loss (dB) ===")
    print(format_report(test_avg).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
