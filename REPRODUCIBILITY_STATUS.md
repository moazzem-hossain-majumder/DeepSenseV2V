# Reproducing the December 10 checks

In a clean checkout, create a Python 3.11 virtual environment and use its interpreter for these commands. Choose an unused output directory.

    python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-ci.txt
    python -m pip check
    python -m pytest -q tests
    python paper/rebuild_evidence.py rebuilt-evidence

The last command reconstructs Stage 299 estimates and intervals, sensitivity tables, outcome bars, full-codebook contrasts, paired geometry and the width figure in a fresh directory. It checks the two summary tables against their block inputs. The outcome figure reproduces the rates in a new rendering. The methods table describes the design. Candidate and checkpoint metadata are saved evidence. A public aggregate checkout cannot regenerate those from raw observations. CI now invokes the isolated rebuild. Local verification ran in the installed Python 3.11 environment. A fresh hosted CI run remains unverified.

## Local assets only

    python -m src.rank_sensitivity --extract
    python -m src.rank_sensitivity
    python -m src.objective_probe

Extraction uses the four explicitly named excluded-scenario geometry NPZs. Without the flag the command verifies the saved nine-policy table and renders the plot. The probe requires the original Stage 117 sample.npz and pinned receipt. It checks code, sample and environment against its [manifest](results/objective_probe/manifest.json) and compares the recorded fit results including final parameter hashes on replay. It uses full-batch CPU optimization and restarts the small run from its seeds. Each objective's own initial and final losses are comparable within that objective only. The sample and trained model binaries are local. Reproduce the underlying learned comparisons with the [earlier local workflow](REPRODUCIBILITY_REPORT.md).

The CPU suite passed 92 tests with eight CUDA-only skips. Independent temporary-output checks matched 13 prior statistical tables and all 297 paired rows, using checkpoint SHA-256 comparisons against recorded metadata. No raw-cache training replay, new drive, or historical zero-read certification was performed.
