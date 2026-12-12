"""Generate the development table from the public block analysis."""
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/'results/review_v2'
LABELS = {
    'f14':'F14',
    'ce':'Transformer CE',
    'rank':'Transformer CE + ranking',
    'greedy30':'Nearest, 30 dB',
    'knn_hit':'Nearest, coverage',
    'knn_power':'Nearest, 15 dB',
    'knn_mix':'Nearest, mixed',
    'forest_hit':'Forest, coverage',
    'forest_power':'Forest, 15 dB',
    'forest_mix':'Forest, mixed',
}


def table():
    with (DATA/'development.csv').open() as stream:
        results = {(r['method'],r['stat']):r for r in csv.DictReader(stream)}
    lines = []
    for arm, name in LABELS.items():
        mean, low, high = (results[arm,k] for k in ['mean','low','high'])
        values = [name, f"{float(mean['hit']):.2f}",f"{float(mean['apl']):.3f}",f"{float(mean['severe']):.2f}"]
        for key, digits in [('delta_hit',2),('delta_apl',3)]:
            if arm == 'f14':
                values.append('---')
            else:
                lo, hi = float(low[key]), float(high[key])
                values.append(f'\u0024[{lo:.{digits}f},{hi:.{digits}f}]\u0024')
        lines.append(' & '.join(values)+r' \\')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    (HERE/'controls.tex').write_text(table())
