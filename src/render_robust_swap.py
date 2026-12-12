"""Generate TVT development-only comparison table from the public summary."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT/'paper/TVT/tables/tab9_robust_swap.tex'


def render():
    with (ROOT/'results/robust_swap_v1/summary.csv').open() as f:
        rows = {a['method']:a for a in csv.DictReader(f)}
    labels = dict(f14='F14',f14seed218='F14 (seed 218)',ce='GPS transformer',
                  rank=r'GPS transformer + ranking \cite{wang2026pimrc}',
                  swin_gps='Shifted windows, GPS',
                  swin_rgb=r'Shifted windows, GPS + RGB \cite{fabiani2024asilomar}',
                  capped='Capped swaps',veto='Capped swaps + veto',
                  guard_only='Gain threshold only (post hoc)',robust='Gain threshold + veto')
    body = []
    for k,label in labels.items():
        r = rows[k]
        delta = '--' if k=='f14' else f"$[{float(r['apl_lo']):+.3f}, {float(r['apl_hi']):+.3f}]$"
        body.append(f"{label} & {float(r['exact']):.2f} & {float(r['hit']):.2f} & "
                    f"{float(r['severe']):.2f} & {float(r['apl']):.3f} & {delta} "+r"\\")
    return r"""\begin{table*}[t]
\centering
\caption{Exploratory development comparisons on 16,643 windows. Neural controls are local adaptations.}
\label{tab:robust_swap}
\footnotesize
\begin{tabular}{lrrrrr}
\toprule
Policy & Exact (\%) & $\leq 3$ dB (\%) & $>10$ dB (\%) & APL (dB) & APL vs.\ F14, 95\% range (dB) \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabular}
\par\smallskip
\begin{minipage}{0.96\textwidth}\footnotesize
All select five beams. GPS transformers use seed 218. Shifted-window models use five observations and three seeds.
Other policies use nine observations after warm-up. Paired block ranges compare with three-seed F14.
\end{minipage}
\end{table*}
"""


if __name__=='__main__':
    TABLE.write_text(render(),encoding='utf-8')
