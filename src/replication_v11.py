"""Paired simulations defined by paper/REVIEW_V11_PROTOCOL.md."""
from pathlib import Path
from types import FunctionType

import numpy as np
import pandas as pd
import torch

from src import sim_3gpp_v2v_v9 as sim
from src.startup_v10 import past_only

OUT = Path(__file__).resolve().parents[1] / "results/review_v11"
SEEDS = (610071, 610073, 610079, 610081, 610087)


def policies(bt, gpu):
    """Same L1 and five-probe policies as the frozen comparison."""
    n, frames, p = bt["n_drives"], bt["n_frames"], bt["p_all"]
    k3, _, utility = sim.build_ula_kernel(w_u=0.50)
    # A private function namespace restricts evaluation to L1, without patching sim.
    fn = sim._run_bayes_tracker_grid
    tracker = FunctionType(fn.__code__, dict(fn.__globals__, LAGS=(1,)), fn.__name__, fn.__defaults__)
    _, ac, _ = tracker(n, frames, p, bt["spd_del"], bt["rng_del"], bt["omg_del"],
                       bt["rel_imm"], bt["kap_del"], np.full_like(bt["sig_p_del"], .35),
                       k3, utility, sigma_p_mult=np.sqrt(2), sigma_rf0=2., c_lag_sim=1.5,
                       sigma_lik_sim=3., sigma_g_sim=10., run_crc=False, use_gpu=gpu)
    hybrid = np.tile(np.arange(30, 35), (n, frames, 1))
    for t in range(1, frames):
        last = hybrid[:, t - 1]
        obs = np.take_along_axis(p[:, t - 1], last, axis=1)
        win = last[np.arange(n), obs.argmax(1)]
        hybrid[:, t] = sim.merge(sim.local(win, 3), sim._az_to_spread5(bt["rel_hold"][:, t]), 5)
    return ac[1], hybrid


def channel(p, seed, stress):
    if not stress:
        return p, p
    rng = np.random.default_rng([seed, 107])
    offsets = rng.normal(0, 3, (len(p), 1, 4)).repeat(64, axis=2)
    truth = p + offsets
    return truth, truth + rng.normal(0, 1, p.shape)


def scores(truth, observed, ids):
    probes = np.take_along_axis(observed, ids, axis=2)
    chosen = np.take_along_axis(ids, probes.argmax(2)[..., None], axis=2)
    loss = (truth.max(2) - np.take_along_axis(truth, chosen, axis=2)[:, :, 0])[:, 27:]
    return 100 * (loss <= 3).mean(1), loss.mean(1), 100 * (loss > 10).mean(1)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    gpu = torch.cuda.is_available()
    print(torch.cuda.get_device_name() if gpu else "CPU", flush=True)
    rows = []
    for seed in SEEDS:
        for p in (0., .25):
            batch = past_only(.75, p, 64, seed)
            for stress in (False, True):
                truth, measured = channel(batch["p_all"], seed, stress)
                ac, hyb = policies(dict(batch, p_all=measured), gpu)
                a, al, am = scores(truth, measured, ac)
                h, hl, hm = scores(truth, measured, hyb)
                print(seed, p, stress, a.mean(), h.mean(), (a-h).mean(), flush=True)
                for i in range(64):
                    rows.append(dict(seed=seed, blockage=p, stress=stress, drive=i,
                                     environment="urban" if i < 32 else "highway",
                                     ac=a[i], hybrid=h[i], gain=a[i]-h[i],
                                     ac_loss=al[i], hybrid_loss=hl[i], ac_severe=am[i], hybrid_severe=hm[i]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replication.csv", index=False)
    print(df.groupby("seed")[["ac","hybrid","gain"]].mean())
    print(df.groupby(["stress","blockage"])[["ac","hybrid","gain"]].mean())


if __name__ == "__main__":
    main()
