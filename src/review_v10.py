"""Reproduce fixed-policy sensitivity checks without fitting or selecting models."""
import joblib
import numpy as np
import pandas as pd
import torch

from src.confirmation_v10 import OUT, ROOT
from src.feedback_v8 import CACHE
from src.phase1_baselines_v9 import track_v9
from src.imm_bayes_v9 import load_imm_scenario, calibrate_panel_noise_floor
from src.link_budget_v9 import (collect_test_predictions, compute_panel_handovers,
                                 compute_link_budget, compute_empirical_sinr_and_doppler,
                                 compute_empirical_snr_grid)

P2 = ROOT / "results/phase2_v9"
P3 = ROOT / "results/phase3_v9"


def summary():
    audit = pd.read_csv(P2 / "crc_feasibility_audit.csv")
    audit["attained"] = audit.outage_pct <= audit.alpha * 100
    pareto = pd.read_csv(P2 / "crc_pareto.csv")
    rows = []
    for (th, lag), q in pareto.groupby(["snr_thresh_db", "lag"]):
        f = q[q.family == "fixed_k"]
        for r in q[q.family == "online_crc"].itertuples():
            better = f[(f.mean_k <= r.mean_k) & (f.outage_pct <= r.outage_pct)
                       & ((f.mean_k < r.mean_k) | (f.outage_pct < r.outage_pct))]
            rows.append(dict(threshold=th, lag=lag, alpha=r.param, mean_k=r.mean_k,
                             outage=r.outage_pct, coverage=r.cov_pct, dominated=bool(len(better)),
                             dominating_k="|".join(str(int(k)) for k in better.mean_k)))
    return audit, pd.DataFrame(rows)


def check_table(df, name):
    expected = pd.read_csv(P3 / (name + ".csv"))
    def ordered(x):
        return x.sort_values(list(expected.columns)).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(df), ordered(expected), atol=1e-5, rtol=1e-6)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    print("GPU", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)
    bundles = collect_test_predictions()
    for fn, name in [(compute_panel_handovers, "panel_handover"),
                     (compute_link_budget, "link_budget_deepsense"),
                     (compute_empirical_sinr_and_doppler, "link_budget_empirical_doppler")]:
        check_table(fn(bundles), name)
    rows, points = [], []
    for s, (dv, d, pred) in bundles.items():
        p = d["power"].astype(float)
        best = np.argsort(-p, axis=1)[:, 0]
        floor_db = calibrate_panel_noise_floor(load_imm_scenario(s, "train")["power"])
        train_snr = np.maximum(10 ** ((p - np.repeat(floor_db, 64)) / 10) - 1, 0)
        offline_snr = compute_empirical_snr_grid(p)
        ici = ((2 * np.pi * d["speed"] * 62.64e9 / 299792458 / 120e3) ** 2) / 12
        for mode in ("hybrid", "fixed_mix"):
            name = "menu_" + mode + "1"
            picks, point = track_v9(dv, 1, joblib.load(CACHE / f"fold{s}.joblib")[0],
                                    mode, guide=pred["menu_conditional"], return_point=True)
            np.testing.assert_array_equal(picks, pred[name])
            points.append(dict(s=s, method=name, n=len(best),
                               persistence=100 * (best == point).mean(),
                               first_slot=100 * (best == picks[:, 0]).mean()))
        for lag in (1, 5, 24):
            for prefix in ("imm_bayes", "menu_fixed_mix", "menu_hybrid"):
                name = prefix + str(lag)
                picks = pred[name]
                idx = np.arange(len(p))
                sel = picks[idx, p[idx[:, None], picks].argmax(1)]
                gap = p.max(1) - p[idx, sel]
                for source, snr in [("offline_sweep", offline_snr), ("static_train", train_snr)]:
                    x = snr[idx, sel]
                    z = x / (1 + ici * x)
                    rows.append(dict(s=s, method=name, source=source, n=len(best),
                                     coverage=100 * (gap <= 3).mean(), loss=gap.mean(),
                                     severe=100 * (gap > 10).mean(),
                                     eta=(1 - 5 * 105 / 100000) * np.log2(1 + z).mean(),
                                     outage3=100 * (z < 10**0.3).mean()))
    rates = pd.DataFrame(rows)
    rates.to_csv(OUT / "floor_sensitivity.csv", index=False)
    point_df = pd.DataFrame(points)
    point_df.to_csv(OUT / "persistence.csv", index=False)
    path = P2 / "official_challenge_metrics.csv"
    table = pd.read_csv(path, float_precision="round_trip").set_index("method")
    for name in table.index:
        if name in set(point_df.method):
            table.loc[name, "pre_probe_top1_pct"] = point_df[point_df.method == name].persistence.mean()
        elif not name.startswith("imm_bayes") and name != "morais_official_gps":
            table.loc[name, "pre_probe_top1_pct"] = np.nan
    table.reset_index().to_csv(path, index=False)
    audit, dom = summary()
    dom.to_csv(OUT / "dominance.csv", index=False)
    print(rates.groupby(["source","method"])[["eta","outage3"]].mean().round(4))
    print(point_df.groupby("method").persistence.mean(), audit.attained.sum(), dom.dominated.sum())


if __name__ == "__main__":
    run()
