"""Inventory tracked paths and index narrative claims without opening dataset partitions."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/statistical_audit"

def write(name, fields, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)

def main():
    OUT.mkdir(exist_ok=True, parents=True)
    paths = subprocess.check_output(["git","ls-tree","-r","--name-only","-z","c343722"],cwd=ROOT).decode().strip("\0").split("\0")
    write("tracked_inventory.csv",["path"],((p,) for p in paths))
    matches = []
    for name in paths:
        path = Path(name)
        if path.suffix.lower() != ".md" or path.parts[0] in ("data","results",".github"):
            continue
        historical = subprocess.check_output(["git", "show", f"c343722:{name}"], cwd=ROOT, stderr=subprocess.DEVNULL).decode("utf-8-sig",errors="replace")
        for i,line in enumerate(historical.splitlines(),1):
            if re.search(r'\d|first.ever|state.of.the.art|throughput|conformal|outage|caus',line,re.I):
                matches.append((name,i,line.strip()))
    write("narrative_claim_index.csv",["source","line","text"],matches)
    cfgs=[]
    for folder in sorted((ROOT/"results/swin_comparison_v1").glob("stage*")):
        if not (folder/"result.json").is_file():continue
        result=json.loads((folder/"result.json").read_text())
        ck=folder/"best.pt"
        actual=hashlib.sha256(ck.read_bytes()).hexdigest()
        assert actual==result["checkpoint_sha256"]
        history=json.loads((folder/"fusion_ce_history.json").read_text())
        assert len(history)==12
        expected=max(history,key=lambda row:(row["val"]["macro_success5"],row["epoch"]))["epoch"]
        assert expected==result["best_epoch"]
        cfgs.append((folder.name,actual,expected,len(history)))
    assert len(cfgs)==30
    write("checkpoint_checks.csv",["stage","sha256","selected_epoch","epochs"],cfgs)
    (OUT/"audit_versions.json").write_text(json.dumps({pkg:version(pkg) for pkg in ["torch","torchvision","numpy","pandas","scipy","matplotlib","pytest"]},indent=2))
if __name__=="__main__":
    main()
