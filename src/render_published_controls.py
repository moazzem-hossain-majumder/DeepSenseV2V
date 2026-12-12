"""Regenerate the development-only published controls table from aggregate rates."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT/'paper/TVT/tables/tab8_published_controls.tex'


def render():
    with (ROOT/'results/published_controls_v1/all.csv').open() as f:
        rows = {r['method']:r for r in csv.DictReader(f)}
    labels = {'f14':'F14', 'gps':'GPS trajectory', 'avgpow':r'AvgPow \cite{va2017fingerprinting}',
              'knn128':r'KNN-128 \cite{morais2023position}', 'knn16':'KNN-16 (sensitivity)'}
    body = []
    for k,label in labels.items():
        a = rows[k]
        interval = '--' if k=='f14' else f"$[{float(a['apl_lo']):+.3f}, {float(a['apl_hi']):+.3f}]$"
        body.append(f"{label} & {float(a['exact']):.2f} & {float(a['hit']):.2f} & "
                    f"{float(a['severe']):.2f} & {float(a['apl']):.3f} & {interval} "+r"\\")
    return r"""\begin{table*}[!t]
\centering
\caption{Adapted decision rules on development validation only (16,643 windows). All methods use five probes.}
\label{tab:published_controls}
\footnotesize
\begin{tabular}{lrrrrr}
\toprule
Method & Exact hit (\%) & $\leq 3$ dB (\%) & $>10$ dB (\%) & APL (dB) & APL vs.\ F14, 95\% range (dB) \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabular}
\par\smallskip
\begin{minipage}{0.96\textwidth}\footnotesize
Local V2V adaptations use standardized GPS history and a common warm-up. AvgPow ranks mean linear power over 128 neighbors.
KNN ranks winner counts. Values are equal-scenario averages. Ranges use paired within-scenario block resampling.
\end{minipage}
\end{table*}
"""


if __name__=='__main__':
    TABLE.write_text(render(),encoding='utf-8')
