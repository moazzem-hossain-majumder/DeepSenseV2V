"""Read-only export audit and synthetic angular ambiguity stress test, CPU only."""
import argparse
import importlib.util
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def inspect_export(path):
    df = pd.read_csv(path)
    seconds = pd.to_datetime(df.time_stamp_utc,utc=True).diff().dt.total_seconds().dropna()
    def read(relative):
        target = (path.parent/relative).resolve()
        assert target.is_relative_to(path.parent.resolve())
        values = np.loadtxt(target)
        assert values.shape==(64,) and np.isfinite(values).all()
        return values
    p = np.stack([np.concatenate([read(row[f'unit1_pwr{i}']) for i in range(1,5)])
                  for _,row in df.iterrows()])
    ids = df.y1_unit1_overall_beam.to_numpy(dtype=int)
    assert ids.min()>=0 and ids.max()<256
    return dict(n=len(p),step_seconds=sorted(seconds.unique().tolist()),
                consistent_peak=int((np.abs(p.max(1)-df.max_rx_power_dbm)<.006).sum()),
                argmax_equal=int((p.argmax(1)==ids).sum()),
                recorded_within_rounding=int(((p.max(1)-p[np.arange(len(p)),ids])<=.00011).sum()),
                csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('backend',type=Path,help='Trusted local simulator backend directory')
    parser.add_argument('exports',type=Path)
    args = parser.parse_args()
    source = args.backend/'gpu_physics_engine.py'
    spec = importlib.util.spec_from_file_location('physics',source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = module.DhakaGPUPhysicsEngine(device=torch.device('cpu'))
    vectors = engine.codebook_steering_vectors.numpy()
    corr = abs(vectors@vectors.conj().T)
    np.fill_diagonal(corr,0)
    audit = dict(engine_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 aliased_beams=int((corr.max(1)>.999999).sum()),exports={})
    for folder in sorted(args.exports.glob('scenario*')):
        audit['exports'][folder.name] = inspect_export(folder/(folder.name+'.csv'))
    # Matched random draws isolate scattering and front/back ambiguity.
    def sweep(angle,seed):
        np.random.seed(seed)
        torch.manual_seed(seed)
        out = engine.compute_mmwave_channel((0,0,0),(0,0,0),0,0,36,36,50,angle,[])
        return np.concatenate([out[f'pwr{i}'] for i in range(1,5)])
    a,b = [np.stack([sweep(f(i),218+i) for i in range(360)])
           for f in (lambda i:i,lambda i:(180-i)%360)]
    audit['mirrored_angles'] = dict(n=len(a),peak_same=int((a.argmax(1)==b.argmax(1)).sum()),
        within3=int(((b.max(1)-b[np.arange(len(a)),a.argmax(1)])<=3).sum()))
    print(json.dumps(audit,indent=2))
    root = Path(__file__).resolve().parents[1]/'results/robust_swap_v1'
    root.mkdir(exist_ok=True)
    (root/'simulation.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
