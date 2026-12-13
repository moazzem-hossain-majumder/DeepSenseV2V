"""Consistency, LaTeX structure, and CSV-to-table verification tests for IEEE TVT assets."""
import re
import unittest
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TVT = ROOT / "paper/TVT"
FIG_DIR = TVT / "figures"
TAB_DIR = TVT / "tables"


@pytest.mark.public_evidence
class TestPaperAssets(unittest.TestCase):
    def test_exploratory_power_table(self):
        from src.render_power_extension import TABLE, render
        text = TABLE.read_text(encoding="utf-8")
        self.assertEqual(text, render())
        self.assertIn("Development validation only", text)
        template = (TVT / "author_template.tex").read_text(encoding="utf-8")
        self.assertLess(template.index("Primary evaluation of F14"), template.index("tab7_exploratory_power"))
        self.assertLess(template.index("tab6_per_block_lobo"), template.index("tab7_exploratory_power"))
        self.assertIn("F14 (primary reference) & 1.955", text)

    def test_figures_exist_and_nonempty(self):
        stems = [
            "fig1_method_ladder",
            "fig2_accuracy_power_paradox",
            "fig3_scenario_and_loso",
            "fig4_outage_cdf_and_rescue",
            "fig5_spectral_efficiency",
            "fig6_s38_diagnostics",
        ]
        for st in stems:
            for ext in ("png", "pdf"):
                p = FIG_DIR / f"{st}.{ext}"
                self.assertTrue(p.exists(), f"Missing {p}")
                self.assertGreater(p.stat().st_size, 5000, f"Tiny/empty figure {p}")

    def test_tables_match_frozen_csvs(self):
        comb = pd.read_csv(ROOT / "results/locked_eval_v1/combined_val_calib_test.csv")
        test_df = comb[comb["split"] == "test"].set_index("method")
        val_df = comb[comb["split"] == "val"].set_index("method")

        t1 = (TAB_DIR / "tab1_locked_main.tex").read_text(encoding="utf-8")
        t2 = (TAB_DIR / "tab2_per_scenario_loso.tex").read_text(encoding="utf-8")
        t3 = (TAB_DIR / "tab3_controls_and_ablations.tex").read_text(encoding="utf-8")
        t4 = (TAB_DIR / "tab4_study_progression.tex").read_text(encoding="utf-8")
        t5 = (TAB_DIR / "tab5_complexity_latency.tex").read_text(encoding="utf-8")
        lat_df = pd.read_csv(ROOT / "results/locked_eval_v1/inference_latency.csv").set_index("method")
        for fname in (
            "spectral_efficiency.csv",
            "spectral_efficiency_vs_frame.csv",
            "inference_latency.csv",
            "hardware_env.json",
            "scenario_kinematics_diagnostics.csv",
            "s38_error_buckets.csv",
            "s38_risk_quintiles.csv",
        ):
            self.assertTrue((ROOT / "results/locked_eval_v1" / fname).exists(), f"Missing {fname}")

        # Spot-check Champion F14 and GPU F12 numbers directly against CSV
        f14_t = test_df.loc["f14_power_aware_f11"]
        f12_t = test_df.loc["f12_gpu_neural_setcover"]
        f14_v = val_df.loc["f14_power_aware_f11"]
        self.assertIn(f"{f14_t['hit_3db']:.2f}", t1)
        self.assertIn(f"{f14_t['apl_db']:.3f}", t1)
        self.assertIn(f"{f12_t['top5_exact']:.2f}", t1)
        self.assertIn(f"{f14_t['omit39_apl']:.3f}", t2)
        self.assertIn(f"{f14_t['loso_gps_3db_min']:+.2f}", t2)
        self.assertIn(f"{f14_t['dapl_vs_f11']:+.3f}", t3)
        self.assertIn(f"{f14_v['hit_3db']:.2f}", t4)
        self.assertIn(f"{lat_df.loc['f14_power_aware_f11', 'latency_b1_ms']:.2f}", t5)
        self.assertIn(f"{lat_df.loc['f14_power_aware_f11', 'serialized_mb_1seed']:.2f}", t5)

    def test_bibtex_valid(self):
        import json
        bib = (TVT / "references.bib").read_text(encoding="utf-8")
        entries = re.findall(r"@(\w+)\{([^,]+),", bib)
        keys = [k for _, k in entries]
        self.assertEqual(len(keys), 48)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(bib.count("{"), bib.count("}"))
        self.assertNotIn("&amp;", bib)
        self.assertNotIn(r"\&amp;", bib)

        blocks = re.split(r"(?=@\w+\{)", bib.strip())
        blocks = [b for b in blocks if b.strip()]
        self.assertEqual(len(blocks), len(keys))
        for b in blocks:
            self.assertRegex(b, r"\bauthor\s*=")
            self.assertRegex(b, r"\btitle\s*=")
            self.assertRegex(b, r"\byear\s*=")
            self.assertTrue(bool(re.search(r"\bdoi\s*=", b) or re.search(r"\bhowpublished\s*=", b)))

        cat_path = TVT / "REFERENCES_VERIFIED.md"
        cache_path = TVT / "references_crossref_cache.json"
        self.assertTrue(cat_path.exists() and cache_path.exists())
        cat_txt = cat_path.read_text(encoding="utf-8")
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cache), 30)
        for k in keys:
            self.assertIn(f"`{k}`", cat_txt)

    def test_author_template_structure_and_links(self):
        tex = (TVT / "author_template.tex").read_text(encoding="utf-8")
        self.assertIn(r"\bibliography{references}", tex)
        self.assertIn("Author names in approved order", tex)
        self.assertEqual(tex.count(r"\begin{document}"), 1)
        self.assertEqual(tex.count(r"\end{document}"), 1)

        begins = re.findall(r"\\begin\{([^}]+)\}", tex)
        ends = re.findall(r"\\end\{([^}]+)\}", tex)
        self.assertEqual(sorted(begins), sorted(ends))

        for rel in re.findall(r"\\input\{([^}]+)\}", tex):
            self.assertTrue((TVT / rel).exists(), f"Missing input {rel}")
        for fig_rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
            self.assertTrue((FIG_DIR / fig_rel).exists(), f"Missing figure {fig_rel}")

    def test_final_statistical_audit_and_tab6_parity(self):
        audit_dir = ROOT / "results/final_audit"
        req = (
            "split_identity_verification.csv",
            "per_block_calib.csv",
            "per_block_locked_test.csv",
            "leave_one_block_out_test.csv",
            "per_scenario_and_seed_audit.csv",
            "ci_sensitivity_audit.csv",
            "claim_to_evidence_map.csv",
            "STATISTICAL_AUDIT_REPORT.md",
        )
        for fname in req:
            self.assertTrue((audit_dir / fname).exists(), f"Missing final audit artifact {fname}")
        self.assertTrue((TVT / "TVT_SUBMISSION_CHECKLIST.md").exists())

        t6 = (TAB_DIR / "tab6_per_block_lobo.tex").read_text(encoding="utf-8")
        blk_df = pd.read_csv(audit_dir / "per_block_locked_test.csv")
        lobo_df = pd.read_csv(audit_dir / "leave_one_block_out_test.csv")
        f14_blk = blk_df[blk_df["method"] == "f14_power_aware_f11"]
        self.assertEqual(len(f14_blk), 13)
        self.assertEqual(len(lobo_df), 13)

        # Verify macro scenario-weighted mean of per_block matches combined_val_calib_test.csv
        comb = pd.read_csv(ROOT / "results/locked_eval_v1/combined_val_calib_test.csv")
        f14_test_csv = comb[(comb["split"] == "test") & (comb["method"] == "f14_power_aware_f11")].iloc[0]
        scen_means_3 = f14_blk.groupby("scenario").apply(
            lambda g: (g["hit_3db_mean"] * g["n_windows"]).sum() / g["n_windows"].sum(),
            include_groups=False,
        )
        self.assertAlmostEqual(float(scen_means_3.mean()), float(f14_test_csv["hit_3db"]), places=5)
        self.assertIn(f"[{lobo_df['delta_f14_vs_gps_3db'].min():+.2f}, {lobo_df['delta_f14_vs_gps_3db'].max():+.2f}]", t6)
        self.assertIn(f"[{lobo_df['delta_f14_vs_gps_apl'].min():+.2f}, {lobo_df['delta_f14_vs_gps_apl'].max():+.2f}]", t6)

    def test_source_of_truth_and_narrative_separation(self):
        root_deliverables = (
            "FINAL_SOURCE_OF_TRUTH.md",
            "FINAL_CLAIM_CONSISTENCY_REPORT.md",
            "FINAL_MANUSCRIPT_READINESS_REPORT.md",
            "FINAL_REPRODUCIBILITY_SCOPE.md",
            "UPDATED_IEEE_TVT_ACTION_CHECKLIST.md",
            "README.md",
        )
        for fname in root_deliverables:
            p = ROOT / fname if fname == "README.md" else ROOT / "docs/historical" / fname
            self.assertTrue(p.exists(), f"Missing research record {fname}")
            self.assertGreater(p.stat().st_size, 1500, f"Unexpectedly small {fname}")
        self.assertTrue((TVT / "README.md").exists(), "Missing paper/TVT/README.md")

        story_b_files = (
            ROOT / "paper/V2V_BEAM_FORECASTING_MANUSCRIPT.md",
            TVT / "manuscript.tex",
            TVT / "PRE_SUBMISSION_REVIEW.md",
            ROOT / "docs/historical/IEEE_TVT_FINAL_READINESS.md",
            ROOT / "docs/historical/MANUSCRIPT_CONSISTENCY_REPORT.md",
            ROOT / "docs/historical/PUBLICATION_CLAIM_MATRIX.md",
        )
        for p in story_b_files:
            head = p.read_text(encoding="utf-8")[:600]
            self.assertIn("HISTORICAL / SUPERSEDED — STORY B", head, f"Missing Story B historical banner in {p}")

        # Verify every citation key suggested in author_template.tex exists in references.bib
        bib = (TVT / "references.bib").read_text(encoding="utf-8")
        bib_keys = set(k for _, k in re.findall(r"@(\w+)\{([^,]+),", bib))
        tex = (TVT / "author_template.tex").read_text(encoding="utf-8")
        for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
            for ck in grp.split(","):
                self.assertIn(ck.strip(), bib_keys, f"Unknown citation key {ck.strip()} in author_template.tex")


if __name__ == "__main__":
    unittest.main()
