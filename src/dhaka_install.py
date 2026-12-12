"""Add v2 alongside the original simulator without replacing its working files."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def install(sim):
    sim = sim.resolve(strict=True)
    if not (sim/'backend/dhaka_routes.py').is_file() or not (sim/'frontend').is_dir():
        raise ValueError('Expected Dhaka simulator root')
    replay = sim/'frontend/dhaka-v2.html'
    runner = sim/'run_dhaka_v2.py'
    if replay.exists() or runner.exists():
        raise FileExistsError('v2 already present')
    runner.write_text('import subprocess, sys\nfrom pathlib import Path\n'
        +f'root = Path({str(ROOT)!r})\n'
        +f'subprocess.run([{sys.executable!r}, "-m", "src.dhaka_export", *sys.argv[1:]], cwd=root, check=True)\n')
    shutil.copyfile(ROOT/'results/dhaka_v2/replay.html',replay)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('simulator',type=Path)
    install(parser.parse_args().simulator)
