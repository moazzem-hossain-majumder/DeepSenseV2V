"""Automated CSV-to-LaTeX numerical consistency test for DeepSense-V2V.tex & supplement.tex."""
from src.verify_manuscript_numbers_v9 import verify_all


def test_manuscript_and_supplement_numbers_match_csvs():
    verify_all(atol=0.015)
