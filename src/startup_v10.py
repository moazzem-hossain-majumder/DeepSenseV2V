"""Post hoc startup sensitivity. Keep the prospective run and its functions intact."""
from types import FunctionType
import numpy as np
import pandas as pd
import torch

from src import sim_3gpp_v2v_v9 as sim
from src.confirmation_v10 import N, OUT, SEED


class ZeroHistory:
    """Only change left padding in the frozen feature generator, never global NumPy."""
    def __getattr__(self, key):
        return getattr(np, key)

    @staticmethod
    def pad(x, widths, mode):
        assert mode == "edge" and widths[1] in ((2, 0), (10, 0), (24, 0))
        return np.pad(x, widths, mode="constant", constant_values=0)


def past_only(sigma, blockage, n=N, seed=SEED, driver=sim.simulate_drive):
    fn = sim._simulate_batch
    env = dict(fn.__globals__, np=ZeroHistory(), simulate_drive=driver)
    return FunctionType(fn.__code__, env)(sigma, blockage, n, seed)


def compare(bt, gpu):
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
    def coverage(ids):
        loss = p.max(2) - np.take_along_axis(p, ids, axis=2).max(2)
        return 100 * (loss[:, 27:] <= 3).mean(1)
    return coverage(ac[1]), coverage(hybrid)


def main():
    gpu = torch.cuda.is_available()
    print("device", torch.cuda.get_device_name() if gpu else "CPU", flush=True)
    prior = pd.read_csv(OUT / "confirmation.csv").pivot(index=["p_blk", "sigma_p"],
                                                        columns="method", values="cov_pct")
    rows = []
    for (p, sigma), r in prior.iterrows():
        base = sim._simulate_batch(sigma, p, N, SEED)
        new = past_only(sigma, p)
        np.testing.assert_array_equal(base["p_all"], new["p_all"])
        a, h = compare(base, gpu)
        np.testing.assert_allclose([a.mean(), h.mean()], [r.imm_bayes_frozen1, r.fixed_hybrid1], atol=1e-7)
        az, hz = compare(new, gpu)
        print(p, sigma, az.mean(), hz.mean(), (az - hz).mean(), flush=True)
        for i in range(N):
            rows.append(dict(p_blk=p, sigma_p=sigma, drive=i, environment="urban" if i < N//2 else "highway",
                             ac_original=a[i], hybrid_original=h[i], ac_past=az[i], hybrid_past=hz[i]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "startup.csv", index=False)
    print(df[["ac_past", "hybrid_past"]].mean(), "delta", (df.ac_past - df.hybrid_past).mean())


if __name__ == "__main__":
    main()
