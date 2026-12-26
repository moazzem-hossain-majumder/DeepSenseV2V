"""Programmatic CSV-to-LaTeX numerical consistency verifier for DeepSense-V2V.tex & supplement.tex."""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "results" / "phase2_v9"
P3 = ROOT / "results" / "phase3_v9"
CUR = ROOT / "paper" / "deliverables" / "current"


def _strip_tex(s):
    """Strip TeX formatting commands from a single cell and extract floating numbers."""
    s = s.replace(r"\%", "").replace("$", "")
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\_", "_").replace(r"\ ", " ").replace("~", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", _strip_tex(s).replace("−", "-"))]


def _extract_table_rows(tex_text, label):
    """Extract body data rows (split on '&') from the table carrying \\label{label}."""
    m = re.search(rf"\\label\{{{re.escape(label)}\}}.*?\\toprule(.*?)\\bottomrule", tex_text, flags=re.S)
    assert m, f"Could not find table {label}"
    block = m.group(1)
    m_mid = re.search(r"\\midrule(.*)", block, flags=re.S)
    assert m_mid, f"Could not find \\midrule in table {label}"
    rows = []
    for raw_line in m_mid.group(1).splitlines():
        ln = raw_line.strip()
        if not ln or ln.startswith("\\midrule") or ln.startswith("\\cmidrule") or ln.startswith("%"):
            continue
        if ln.endswith("\\\\"):
            ln = ln[:-2]
        cells = [_strip_tex(c) for c in ln.split("&")]
        rows.append(cells)
    return rows


def verify_all(atol=0.015):
    """Assert numerical agreement between all manuscript/supplement tables and verified CSVs."""
    main_tex = (CUR / "DeepSense-V2V.tex").read_text(encoding="utf-8")
    supp_tex = (CUR / "supplement.tex").read_text(encoding="utf-8")

    # Reject any markdown bold ** left inside TeX
    assert "**" not in main_tex, "Found literal markdown ** inside DeepSense-V2V.tex"
    assert "**" not in supp_tex, "Found literal markdown ** inside supplement.tex"

    tsum = pd.read_csv(P2 / "test_summary.csv").set_index(["group", "method"])
    esum = pd.read_csv(P2 / "external_baselines.csv").set_index(["group", "method"])
    scen = pd.read_csv(P2 / "test_scenario.csv").set_index(["s", "group", "method"])
    paired = pd.read_csv(P2 / "paired.csv").set_index(["group", "metric", "method", "ref"])
    epaired = pd.read_csv(P2 / "external_paired.csv").set_index(["group", "metric", "method", "ref"])
    lobo = pd.read_csv(P2 / "lobo_sensitivity.csv").set_index(["method", "ref", "metric"])
    chall = pd.read_csv(P2 / "official_challenge_metrics.csv").set_index("method")
    comp = pd.read_csv(P2 / "complexity_profile.csv").set_index("method")
    crc_sum = pd.read_csv(P2 / "crc_summary.csv").set_index(["snr_thresh_db", "lag", "alpha"])
    faud = pd.read_csv(P2 / "crc_feasibility_audit.csv").set_index(["snr_thresh_db", "lag", "alpha"])
    lb = pd.read_csv(P3 / "link_budget_deepsense.csv").set_index(["rho0", "range_bin", "method"])
    ho = pd.read_csv(P3 / "panel_handover.csv").set_index("method")
    emp = pd.read_csv(P3 / "link_budget_empirical_doppler.csv").set_index(["tau_sw_us", "method"])
    sens = pd.read_csv(P3 / "link_budget_sensitivity.csv").set_index(["n_exp", "method"])
    fc = pd.read_csv(P3 / "frozen_confirmation_3gpp.csv")
    fc_all = fc.groupby("method")[["cov_pct", "loss_db"]].mean()
    fc_75 = fc[fc.sigma_p == 0.75].set_index(["p_blk", "method"])
    ph = pd.read_csv(P3 / "sim_3gpp_phase.csv").set_index(["sigma_p", "p_blk", "method"])
    st = pd.read_csv(P3 / "stress_dhaka_summary.csv").set_index(["case", "method"])
    abl = pd.read_csv(P2 / "ablation_train.csv").set_index(["variant", "lag", "group"])

    errs = []

    def chk(a, b, tag):
        tol = 0.00005001 if tag.endswith((" rw_p", " perm_p")) else atol
        if not abs(float(a) - float(b)) <= tol:
            errs.append(f"{tag}: tex={a} vs csv={float(b):.4f} (diff={abs(float(a)-float(b)):.4f})")

    # 1. Table I: DeepSense regimes
    ds_map = {
        "Morais adapted": ("ext", "morais_official_gps"),
        "Original menu_raw": ("ts", "menu_raw"),
        "Cond. GPS menu_cond.": ("ts", "menu_conditional"),
        "AC-Menu": ("ts", "imm_menu_gps"),
        "AC-GPS": ("ts", "imm_gps"),
        "Vis360-GRU (F+R RGB), L=1": ("ext", "vis360_gru_rf_gps1"),
        "Vis-GRU (Rear RGB), L=1": ("ext", "vis_gru_rf_gps1"),
        "Angle-Rel. Trans., L=1": ("ext", "trans_rf_gps1"),
        "Angle-Rel. GRU, L=1": ("ext", "res_gru_rf_gps1"),
        "LinUCB Bandit, L=1": ("ext", "linucb_rf_gps1"),
        "UCB Bandit, L=1": ("ext", "ucb_bandit1"),
        "Circular EKF, L=1": ("ext", "ekf_rf_gps1"),
        "menu_hybrid1": ("ts", "menu_hybrid1"),
        "menu_fixed_mix1": ("ts", "menu_fixed_mix1"),
        "AC-Bayes-Resp, L=1": ("ts", "imm_bayes_resp1"),
        "AC-Bayes, L=1": ("ts", "imm_bayes1"),
        "Angle-Rel. Trans., L=5": ("ext", "trans_rf_gps5"),
        "Vis360-GRU (F+R RGB), L=5": ("ext", "vis360_gru_rf_gps5"),
        "LinUCB Bandit, L=5": ("ext", "linucb_rf_gps5"),
        "Circular EKF, L=5": ("ext", "ekf_rf_gps5"),
        "menu_fixed_mix5": ("ts", "menu_fixed_mix5"),
        "menu_hybrid5": ("ts", "menu_hybrid5"),
        "AC-Bayes-Resp, L=5": ("ts", "imm_bayes_resp5"),
        "AC-Bayes, L=5": ("ts", "imm_bayes5"),
        "Angle-Rel. Trans., L=24": ("ext", "trans_rf_gps24"),
        "Vis360-GRU (F+R RGB), L=24": ("ext", "vis360_gru_rf_gps24"),
        "Circular EKF, L=24": ("ext", "ekf_rf_gps24"),
        "menu_fixed_mix24": ("ts", "menu_fixed_mix24"),
        "menu_hybrid24": ("ts", "menu_hybrid24"),
        "AC-Bayes-Resp, L=24": ("ts", "imm_bayes_resp24"),
        "AC-Bayes, L=24": ("ts", "imm_bayes24"),
    }
    groups5 = ("all", "slow", "mid", "moving", "crossing")
    rows_t1 = _extract_table_rows(main_tex, "tab:ds_regimes")
    assert len(rows_t1) == len(ds_map)
    for row in rows_t1:
        label_c = row[0]
        matched_key = next((k for k in sorted(ds_map, key=len, reverse=True) if k in label_c), None)
        assert matched_key is not None, f"Unmatched Table I row {label_c}"
        src_kind, mkey = ds_map[matched_key]
        src_df = tsum if src_kind == "ts" else esum
        for gi, gname in enumerate(groups5):
            chk(row[2 + 2 * gi], src_df.loc[(gname, mkey), "hit"], f"tab:ds_regimes {mkey} {gname} hit")
            chk(row[3 + 2 * gi], src_df.loc[(gname, mkey), "loss"], f"tab:ds_regimes {mkey} {gname} loss")

    # 2. Table II: Link budget + handovers
    lb_map = {
        "menu_raw": "menu_raw",
        "menu_conditional": "menu_conditional",
        "warm24": "warm24",
        "menu_fixed_mix24": "menu_fixed_mix24",
        "menu_hybrid24": "menu_hybrid24",
        "AC-Bayes, L24": "imm_bayes24",
        "menu_fixed_mix5": "menu_fixed_mix5",
        "menu_hybrid5": "menu_hybrid5",
        "AC-Bayes, L5": "imm_bayes5",
        "menu_hybrid1": "menu_hybrid1",
        "menu_fixed_mix1": "menu_fixed_mix1",
        "AC-Bayes, L1": "imm_bayes1",
    }
    for row in _extract_table_rows(main_tex, "tab:link_handover"):
        k = next(key for key in sorted(lb_map, key=len, reverse=True) if key in row[0])
        mk = lb_map[k]
        chk(row[1], lb.loc[(15.0, "all", mk), "eta"], f"tab:link_handover {mk} eta")
        chk(row[2], lb.loc[(15.0, "short", mk), "outage_0db"], f"tab:link_handover {mk} out_sh")
        chk(row[3], lb.loc[(15.0, "all", mk), "outage_0db"], f"tab:link_handover {mk} out_clp")
        chk(row[4], lb.loc[(15.0, "all", mk), "unclipped_outage_0db"], f"tab:link_handover {mk} out_phys")
        chk(row[5], ho.loc[mk, "imm_cov_pct"], f"tab:link_handover {mk} ho_cov")
        chk(row[6], ho.loc[mk, "imm_loss_db"], f"tab:link_handover {mk} ho_loss")
        chk(row[7], ho.loc[mk, "mean_rec_frames"], f"tab:link_handover {mk} ho_rec")

    # 3. Table III: Feasibility-aware CRC
    for row in _extract_table_rows(supp_tex, "tab:crc"):
        g, lag, alp = float(row[0]), int(row[1]), float(row[2])
        rec = faud.loc[(g, lag, alp)]
        chk(row[3], rec["oracle_outage_pct"], f"tab:crc orac {g}/{lag}/{alp}")
        chk(row[4], rec["mean_k"], f"tab:crc k {g}/{lag}/{alp}")
        chk(row[5], rec["outage_pct"], f"tab:crc out {g}/{lag}/{alp}")
        chk(row[6], rec["excess_outage_pct"], f"tab:crc exc {g}/{lag}/{alp}")
        chk(row[7], rec["mean_k_split_calib"], f"tab:crc k_sc {g}/{lag}/{alp}")
        chk(row[8], rec["outage_split_calib_pct"], f"tab:crc out_sc {g}/{lag}/{alp}")
        chk(row[9], rec["theoretical_bound_pct"], f"tab:crc bnd {g}/{lag}/{alp}")

    # 4. Table IV: Frozen 96-drive 3GPP confirmation
    gpp_map = {
        "raw_gps": "raw_gps",
        "hold_gps": "hold_gps",
        "imu_gps": "imu_gps",
        "AC-GPS": "imm_gps",
        "fixed_hybrid1": "fixed_hybrid1",
        "AC-Frozen, L1": "imm_bayes_frozen1",
        "AC-Bayes, L1": "imm_bayes1",
        "fixed_hybrid5": "fixed_hybrid5",
        "AC-Bayes, L5": "imm_bayes5",
        "AC-CRC, L5": "imm_crc5",
        "fixed_hybrid24": "fixed_hybrid24",
        "AC-Bayes, L24": "imm_bayes24",
        "AC-CRC, L24": "imm_crc24",
    }
    for row in _extract_table_rows(main_tex, "tab:3gpp"):
        mk = next(v for k, v in gpp_map.items() if row[0].startswith(k))
        chk(row[1], fc_75.loc[(0.0, mk), "cov_pct"], f"tab:3gpp LoS cov {mk}")
        chk(row[2], fc_75.loc[(0.0, mk), "loss_db"], f"tab:3gpp LoS loss {mk}")
        chk(row[3], fc_75.loc[(0.25, mk), "cov_pct"], f"tab:3gpp NLoS cov {mk}")
        chk(row[4], fc_75.loc[(0.25, mk), "loss_db"], f"tab:3gpp NLoS loss {mk}")
        chk(row[5], fc_all.loc[mk, "cov_pct"], f"tab:3gpp 8cond cov {mk}")
        chk(row[6], fc_all.loc[mk, "loss_db"], f"tab:3gpp 8cond loss {mk}")

    # 5. Table V: 32-drive Stress suite
    st_cols = ["geometry_cv", "f14_open", "ac_gps", "fixed_hybrid1", "ac_bayes1", "ac_crc1", "ac_bayes24"]
    for row in _extract_table_rows(main_tex, "tab:stress"):
        cname = row[0].split()[0]
        for ci, mk in enumerate(st_cols):
            chk(row[1 + ci], st.loc[(cname, mk), "cov_pct"], f"tab:stress {cname} {mk}")

    # 6. Supplement S1: Per-scenario
    s1_map = {
        "menu_conditional": "menu_conditional",
        "AC-GPS": "imm_gps",
        "AC-Menu": "imm_menu_gps",
        "menu_fixed_mix1": "menu_fixed_mix1",
        "menu_hybrid1": "menu_hybrid1",
        "AC-Bayes-Resp, L1": "imm_bayes_resp1",
        "AC-Bayes, L1": "imm_bayes1",
        "menu_fixed_mix5": "menu_fixed_mix5",
        "menu_hybrid5": "menu_hybrid5",
        "AC-Bayes-Resp, L5": "imm_bayes_resp5",
        "AC-Bayes, L5": "imm_bayes5",
        "menu_fixed_mix24": "menu_fixed_mix24",
        "menu_hybrid24": "menu_hybrid24",
        "AC-Bayes-Resp, L24": "imm_bayes_resp24",
        "AC-Bayes, L24": "imm_bayes24",
    }
    for row in _extract_table_rows(supp_tex, "tab:supp_scen"):
        mk = s1_map[row[0]]
        for si, sc in enumerate((36, 37, 38, 39)):
            chk(row[1 + 2 * si], scen.loc[(sc, "all", mk), "hit"], f"tab:supp_scen s={sc} {mk} hit")
            chk(row[2 + 2 * si], scen.loc[(sc, "all", mk), "loss"], f"tab:supp_scen s={sc} {mk} loss")

    # 7. Supplement S2A: FWER + LOBO
    ci_map = {
        "AC-Bayes L1 vs. menu_conditional": ("int", "imm_bayes1", "menu_conditional"),
        "AC-Bayes L1 vs. menu_hybrid1": ("int", "imm_bayes1", "menu_hybrid1"),
        "AC-Bayes L1 vs. menu_fixed_mix1": ("int", "imm_bayes1", "menu_fixed_mix1"),
        "AC-Bayes-Resp L1 vs. menu_fixed_mix1": ("int", "imm_bayes_resp1", "menu_fixed_mix1"),
        "AC-Bayes L5 vs. menu_fixed_mix5": ("int", "imm_bayes5", "menu_fixed_mix5"),
        "AC-Bayes L5 vs. menu_hybrid5": ("int", "imm_bayes5", "menu_hybrid5"),
        "AC-Bayes L24 vs. menu_fixed_mix24": ("int", "imm_bayes24", "menu_fixed_mix24"),
        "AC-Bayes L24 vs. menu_hybrid24": ("int", "imm_bayes24", "menu_hybrid24"),
        "AC-Bayes L24 vs. menu_conditional": ("int", "imm_bayes24", "menu_conditional"),
        "AC-Bayes L1 vs. Morais adapted GPS": ("ext", "imm_bayes1", "morais_official_gps"),
        "AC-Bayes L1 vs. Circular EKF L1": ("ext", "imm_bayes1", "ekf_rf_gps1"),
        "AC-Bayes L1 vs. UCB Bandit L1": ("ext", "imm_bayes1", "ucb_bandit1"),
        "AC-Bayes L1 vs. LinUCB L1": ("ext", "imm_bayes1", "linucb_rf_gps1"),
        "AC-Bayes L1 vs. Angle-Rel. GRU L1": ("ext", "imm_bayes1", "res_gru_rf_gps1"),
        "AC-Bayes L1 vs. Vis-GRU L1": ("ext", "imm_bayes1", "vis_gru_rf_gps1"),
        "AC-Bayes L1 vs. Angle-Rel. Trans. L1": ("ext", "imm_bayes1", "trans_rf_gps1"),
        "AC-Bayes L1 vs. Vis360-GRU L1": ("ext", "imm_bayes1", "vis360_gru_rf_gps1"),
    }
    for row in _extract_table_rows(supp_tex, "tab:supp_ci"):
        k_match = next(k for k in ci_map if row[0].startswith(k))
        kind, m_a, m_b = ci_map[k_match]
        df_c = paired if kind == "int" else epaired
        rec = df_c.loc[("all", "hit", m_a, m_b)]
        chk(row[1], rec["delta"], f"tab:supp_ci {m_a}-{m_b} delta")
        n95 = _nums(row[2])
        chk(n95[0], rec["low"], f"tab:supp_ci {m_a}-{m_b} low")
        chk(n95[1], rec["high"], f"tab:supp_ci {m_a}-{m_b} high")
        nsim = _nums(row[3])
        c_lo, c_hi = ("sim_low", "sim_high") if kind == "int" else ("bonf_low", "bonf_high")
        chk(nsim[0], rec[c_lo], f"tab:supp_ci {m_a}-{m_b} bonf_low")
        chk(nsim[1], rec[c_hi], f"tab:supp_ci {m_a}-{m_b} bonf_high")
        chk(row[4], rec["rw_p"], f"tab:supp_ci {m_a}-{m_b} rw_p")
        chk(row[5], rec["perm_p"], f"tab:supp_ci {m_a}-{m_b} perm_p")
        if kind == "int":
            nl = _nums(row[6])
            lrec = lobo.loc[(m_a, m_b, "hit")]
            chk(nl[0], lrec["lobo_min"], f"tab:supp_ci lobo min {m_a}-{m_b}")
            chk(nl[1], lrec["lobo_max"], f"tab:supp_ci lobo max {m_a}-{m_b}")

    # 8. Supplement S2B: Challenge & Streaming Complexity
    ch_map = {
        "Morais adapted": ("morais_official_gps", None),
        "Vis360-GRU L1": ("vis360_gru_rf_gps1", "Vis360-GRU (Front+Rear RGB)"),
        "Angle-Rel. Trans. L1": ("trans_rf_gps1", "Angle-Rel. Transformer"),
        "Vis-GRU L1": ("vis_gru_rf_gps1", "Vis-GRU (Rear RGB)"),
        "Angle-Rel. GRU L1": ("res_gru_rf_gps1", "Angle-Rel. GRU"),
        "LinUCB L1": ("linucb_rf_gps1", "Contextual LinUCB (Streaming, CPU)"),
        "Circular EKF L1": ("ekf_rf_gps1", "Circular EKF (Streaming, CPU)"),
        "menu_hybrid1": ("menu_hybrid1", None),
        "menu_fixed_mix1": ("menu_fixed_mix1", None),
        "AC-Bayes-Geom": (None, "AC-Bayes-Geom (0 Trees, Full Streaming, CPU)"),
        "AC-Bayes Core Only": (None, "AC-Bayes Core Diffusion+Greedy (Component Only, CPU)"),
        "AC-Bayes-Resp L1": ("imm_bayes_resp1", "AC-Bayes-Resp (Full Streaming, CPU)"),
        "AC-Bayes L1": ("imm_bayes1", "AC-Bayes (Full Streaming, CPU)"),
    }
    for row in _extract_table_rows(supp_tex, "tab:supp_chall"):
        mk, cpk = ch_map[row[0]]
        if mk is not None:
            r = chall.loc[mk]
            chk(row[2], r["cov_3db_pct"], f"tab:supp_chall {mk} cov")
            chk(row[3], r["apl_probed5_db"], f"tab:supp_chall {mk} apl")
            chk(_nums(row[4])[0], r["post_probe_top1_pct"], f"tab:supp_chall {mk} post_top1")
            if pd.isna(r["pre_probe_top1_pct"]):
                assert row[5] == "N/A", mk
            else:
                chk(row[5], r["pre_probe_top1_pct"], f"tab:supp_chall {mk} pre_top1")
            chk(row[6], r["sel_in_true_top5_pct"], f"tab:supp_chall {mk} tt5")
            chk(row[7], r["mean_circ_dist_beams"], f"tab:supp_chall {mk} circ")
        if cpk is not None:
            cr = comp.loc[cpk]
            chk(_nums(row[8])[0], cr["state_memory_kb"], f"tab:supp_chall {cpk} mem")
            lat_nums = _nums(row[9])
            chk(lat_nums[0], cr["cpu_p50_ms"], f"tab:supp_chall {cpk} p50")
            chk(lat_nums[1], cr["cpu_p95_ms"], f"tab:supp_chall {cpk} p95")
            chk(lat_nums[2], cr["cpu_p99_ms"], f"tab:supp_chall {cpk} p99")

    # 9. Supplement S3: Feasibility-aware Online CRC
    for row in _extract_table_rows(supp_tex, "tab:supp_crc"):
        g, lag, alp = float(row[0]), int(row[1]), float(row[2])
        rec = faud.loc[(g, lag, alp)]
        chk(row[3], rec["oracle_outage_pct"], f"tab:supp_crc orac {g}/{lag}/{alp}")
        chk(row[4], rec["mean_k"], f"tab:supp_crc k {g}/{lag}/{alp}")
        out_n = _nums(row[5])
        chk(out_n[0], rec["outage_pct"], f"tab:supp_crc out {g}/{lag}/{alp}")
        chk(out_n[1], rec["excess_outage_pct"], f"tab:supp_crc exc {g}/{lag}/{alp}")
        chk(row[7], rec["theoretical_bound_pct"], f"tab:supp_crc bnd {g}/{lag}/{alp}")
        if (g, lag, alp) in crc_sum.index and "---" not in row[8]:
            cs = crc_sum.loc[(g, lag, alp)]
            chk(row[8], cs["mean_k_seqreset"], f"tab:supp_crc kseq {g}/{lag}/{alp}")
            chk(_nums(row[9])[0], cs["outage_seqreset_pct"], f"tab:supp_crc oseq {g}/{lag}/{alp}")
            chk(_nums(row[9])[1], cs["bound_seqreset_pct"], f"tab:supp_crc bseq {g}/{lag}/{alp}")
        sc_n = _nums(row[10])
        chk(sc_n[0], rec["mean_k_split_calib"], f"tab:supp_crc ksc {g}/{lag}/{alp}")
        chk(sc_n[1], rec["outage_split_calib_pct"], f"tab:supp_crc osc {g}/{lag}/{alp}")
        chk(row[13], rec["outage_fixed5_pct"], f"tab:supp_crc f5 {g}/{lag}/{alp}")

    # 10. Supplement S4: Held-out 3GPP
    s4_cols = [
        "raw_gps", "hold_gps", "imm_gps", "imu_gps", "fixed_hybrid1", "imm_bayes_frozen1", "imm_bayes1",
        "imm_crc1", "fixed_hybrid5", "imm_bayes5", "imm_crc5", "fixed_hybrid24", "imm_bayes24", "imm_crc24",
    ]
    for row in _extract_table_rows(supp_tex, "tab:supp_3gpp"):
        sp, pb = float(row[0]), float(row[1])
        for ci, mk in enumerate(s4_cols):
            chk(row[2 + ci], ph.loc[(sp, pb, mk), "cov_pct"], f"tab:supp_3gpp {sp}/{pb} {mk}")

    # 11. Supplement S5: Empirical SINR + Sensitivity
    s5_map = {
        "menu_raw": "menu_raw",
        "warm24": "warm24",
        "menu_conditional": "menu_conditional",
        "menu_fixed_mix24": "menu_fixed_mix24",
        "AC-Bayes, L24": "imm_bayes24",
        "menu_fixed_mix5": "menu_fixed_mix5",
        "menu_hybrid5": "menu_hybrid5",
        "AC-Bayes, L5": "imm_bayes5",
        "menu_hybrid1": "menu_hybrid1",
        "menu_fixed_mix1": "menu_fixed_mix1",
        "AC-Bayes, L1": "imm_bayes1",
    }
    for row in _extract_table_rows(supp_tex, "tab:supp_pl"):
        mk = s5_map[row[0]]
        e5 = emp.loc[(5.0, mk)]
        e20 = emp.loc[(20.0, mk)]
        e_nums = _nums(row[1])
        chk(e_nums[0], e5["eta_emp"], f"tab:supp_pl eta5 {mk}")
        chk(e_nums[1], e20["eta_emp"], f"tab:supp_pl eta20 {mk}")
        chk(row[2], e5["eta_emp_nodoppler"], f"tab:supp_pl eta_nd {mk}")
        chk(row[3], e5["outage_3db_emp"], f"tab:supp_pl out3 {mk}")
        chk(_nums(row[4])[0], e5["med_snr_emp_db"], f"tab:supp_pl med_snr {mk}")
        for ni, nval in enumerate((2.0, 2.5, 3.0)):
            sr = sens.loc[(nval, mk)]
            chk(row[5 + 2 * ni], sr["eta"], f"tab:supp_pl n={nval} eta {mk}")
            chk(row[6 + 2 * ni], sr["outage_0db"], f"tab:supp_pl n={nval} out0 {mk}")

    # 12. Supplement S6: Training-only ablations
    for row in _extract_table_rows(supp_tex, "tab:supp_abl"):
        lag = int(row[0])
        var = row[1]
        r_all = abl.loc[(var, lag, "all")]
        r_cr = abl.loc[(var, lag, "crossing")]
        chk(row[2], r_all["hit"], f"tab:supp_abl {var} L{lag} all hit")
        chk(row[3], r_all["loss"], f"tab:supp_abl {var} L{lag} all loss")
        chk(row[4], r_all["score"], f"tab:supp_abl {var} L{lag} all V2")
        chk(row[5], r_cr["hit"], f"tab:supp_abl {var} L{lag} cross hit")
        chk(row[6], r_cr["loss"], f"tab:supp_abl {var} L{lag} cross loss")
        chk(row[7], r_cr["score"], f"tab:supp_abl {var} L{lag} cross V2")

    # Table S8, paired conditions, not independent draws.
    prospective = pd.read_csv(ROOT / "results/review_v10/confirmation.csv")
    pair = prospective.pivot(index=["p_blk", "sigma_p"], columns="method", values="cov_pct")
    startup = pd.read_csv(ROOT / "results/review_v10/startup.csv")
    assert len(startup) == 512 and not startup.duplicated(["p_blk", "sigma_p", "drive"]).any()
    grouped = startup.groupby(["p_blk", "sigma_p"])
    assert grouped.size().eq(64).all()
    means = grouped.mean(numeric_only=True)
    for col, ref in [("ac_original", "imm_bayes_frozen1"), ("hybrid_original", "fixed_hybrid1")]:
        assert (means[col] - pair[ref]).abs().max() < 1e-7
    diff = means.ac_past - means.hybrid_past
    assert (diff > 0).all()
    for value in (means.ac_past.mean(), means.hybrid_past.mean(), diff.mean()):
        assert f"{value:.2f}" in main_tex
    rows = _extract_table_rows(supp_tex, "tab:replication")
    keys = [(float(r[0]), float(r[1])) for r in rows]
    assert len(rows) == 8 and set(keys) == set(pair.index)
    for key, row in zip(keys, rows):
        left, right = pair.loc[key, ["imm_bayes_frozen1", "fixed_hybrid1"]]
        for cell, value in zip(row[2:], [left, right, left - right, diff.loc[key]], strict=True):
            assert abs(float(cell) - value) <= 0.005001, (key, cell, value)
    gain = pair.imm_bayes_frozen1 - pair.fixed_hybrid1
    for value in (pair.imm_bayes_frozen1.mean(), pair.fixed_hybrid1.mean(),
                  gain.mean(), gain.min(), gain.max()):
        assert f"{value:.2f}" in main_tex

    # 13. Inline headline claims in DeepSense-V2V.tex must not carry stale values
    for token in ("80.79\\%", "42.70\\%", "40.78\\%", "13.36\\%", "1{,}944.0\\text{ KB}", "3.376", "0.339", "262.3\\text{ KB}", "0.7256"):
        if token not in main_tex:
            errs.append(f"Expected updated token '{token}' missing from DeepSense-V2V.tex")
    for stale in ("62.13\\%", "42.65\\%", "44.36\\%", "1{,}795.6", "3.114"):
        if stale in main_tex:
            errs.append(f"Stale Phase 7 token '{stale}' found in DeepSense-V2V.tex")
        if stale in supp_tex:
            errs.append(f"Stale Phase 7 token '{stale}' found in supplement.tex")

    from src.tables_v11 import verify
    verify(main_tex, supp_tex)
    if errs:
        raise AssertionError(f"{len(errs)} manuscript/CSV discrepancies:\n" + "\n".join(errs))
    print("ALL MANUSCRIPT & SUPPLEMENT TABLES VERIFIED CONSISTENT WITH CSVs (0 discrepancies).")


if __name__ == "__main__":
    verify_all()
