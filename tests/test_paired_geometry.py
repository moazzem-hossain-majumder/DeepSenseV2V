import numpy as np
import pandas as pd
import pytest
import torch

from src.candidate_physics_audit import evaluate
from src.paired_geometry import OUT, outcomes, rank, summarize
from src.swin_comparison_training import Fusion


def test_frozen_geometry_comparison():
    blocks = pd.read_csv(OUT / "blocks.csv")
    summary = summarize(blocks)
    macro = summary.query("scenario == 'macro'").set_index("arm")
    assert blocks.query("arm == 'gps' and seed == 42").n.sum() == 16643
    np.testing.assert_allclose(macro.loc[["geometry", "gps", "rgb", "spread20"], "success"],
                               [.780365, .685617, .487071, .830317], atol=1e-6)
    assert macro.loc["rgb", "upper"] < 0
    assert macro.loc["spread20", "lower"] > 0
    with pytest.raises(ValueError):
        summarize(blocks.iloc[1:])


def test_selector_and_threshold_boundaries():
    scores = np.zeros((3, 256))
    selected = rank(scores)[:, :5]
    power = np.full_like(scores, -20)
    power[:, 6] = 0
    power[:, 1] = [-3, -10, -11]
    result = outcomes(selected, power)
    assert result["alternative"].tolist() == [True, False, False]
    assert result["severe"].tolist() == [False, False, True]
    with pytest.raises(AssertionError):
        list(evaluate(power, selected, selected + 1, 36, "fixture", 0))
    with pytest.raises(ValueError):
        outcomes(np.zeros_like(selected), power)
    power[:, 9] = 10
    np.testing.assert_array_equal(rank(scores)[:, :5], selected)


def test_matched_gps_inference_ignores_visual_input():
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(42)
        model = Fusion(False).eval()
        gps = torch.randn(2, 5, 9)
        rgb = torch.randn(2, 5, 8, 280)
        output = model(rgb, gps)["logits"]
        assert output.shape == (2, 256) and torch.isfinite(output).all()
        torch.testing.assert_close(output, model(-rgb, gps)["logits"])
        visual = Fusion(True).eval()
        visual.load_state_dict(model.state_dict())
        assert not torch.allclose(visual(rgb, gps)["logits"], visual(-rgb, gps)["logits"])

def test_registered_external_fixture(tmp_path, capsys):
    import json
    from src.external_drive_score import score
    from src.paired_geometry import ROOT
    checks = pd.read_csv(ROOT / "results/statistical_audit/checkpoint_checks.csv").set_index("stage")
    drive = dict(route="fixture", id="mock", date="fixture", location="fixture", blocks=["b"],
                 clock_evidence="fixture", codebook_evidence="fixture", preprocessing_sha256="a"*64)
    (tmp_path / "registration.json").write_text(json.dumps({"drives": [drive]}))
    power = np.zeros((2, 256))
    power[:, 0] = 10
    data = dict(ids=np.arange(2), profiles=power, blocks=np.array(["b", "b"]))
    for n in [269, 270, 279, 280, 289, 290]:
        stage = f"stage{n}"
        data[stage] = np.tile(np.arange(5), (2, 1))
        data[stage + "_ids"] = data["ids"]
        data[stage + "_sha256"] = checks.loc[stage, "sha256"]
    np.savez(tmp_path / "mock.npz", **data)
    score(tmp_path)
    assert "mock" in capsys.readouterr().out
    data["stage269_sha256"] = "mismatch"
    np.savez(tmp_path / "mock.npz", **data)
    with pytest.raises(ValueError, match="Checkpoint"):
        score(tmp_path)
