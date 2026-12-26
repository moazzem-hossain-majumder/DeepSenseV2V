"""Compile, check and bundle both discussion documents within the repository."""
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED
from src.verify_manuscript_numbers_v9 import verify_all, ROOT, CUR

BUILD = ROOT / ".project-local/build11"


def bundle(name, files):
    dest = BUILD / name
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        for f in files:
            z.write(CUR / f, arcname=f)
    with ZipFile(dest) as z:
        assert z.testzip() is None
        for f in files:
            assert z.read(f) == (CUR / f).read_bytes()
    shutil.copyfile(dest, CUR / name)


def main():
    verify_all()
    BUILD.mkdir(exist_ok=True, parents=True)
    for file in ("DeepSense-V2V", "supplement"):
        with (BUILD / f"{file}.out.txt").open("w") as log:
            subprocess.run(["tectonic", "--keep-logs", "--outdir", str(BUILD), f"{file}.tex"],
                           cwd=CUR, stdout=log, stderr=subprocess.STDOUT, check=True)
        info = (BUILD / f"{file}.log").read_text(encoding="utf-8", errors="replace")
        for trouble in ("Overfull", "undefined references", "Warning: Citation", "Missing character:"):
            if trouble in info:
                raise ValueError(f"{file}: check {trouble} in TeX log")
    for file in ("DeepSense-V2V.pdf", "supplement.pdf"):
        shutil.copyfile(BUILD / file, CUR / file)
    bundle("DeepSense-V2V-source.zip", ["DeepSense-V2V.tex", "references.bib",
                                      "fig1_regimes.pdf", "fig2_robustness.pdf",
                                      "fig3_3gpp_phase.pdf", "fig4_cdf_trajectory.pdf"])
    bundle("Supplement-source.zip", ["supplement.tex", "references.bib"])
    bundle("Peer-review.zip", ["DeepSense-V2V.pdf", "supplement.pdf", "REVIEW.md",
                               "DeepSense-V2V-source.zip", "Supplement-source.zip"])


if __name__ == "__main__":
    main()
