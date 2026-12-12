"""Build the exploratory TVT table from public development aggregates only."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'results/constrained_power_v1/summary.csv'
TABLE = ROOT/'paper/TVT/tables/tab7_exploratory_power.tex'
LABELS = dict(f14='F14 (primary reference)', direct='Direct greedy selection',
              free='Unconstrained swap', constrained='Constrained swap',
              strict='Strict constrained swap')


def render():
    with SOURCE.open(encoding='utf-8') as f:
        rows = {r['method']: r for r in csv.DictReader(f)}
    assert rows.keys() == LABELS.keys()
    base = float(rows['f14']['apl'])
    body = []
    for key,label in LABELS.items():
        a = {k:float(v) for k,v in rows[key].items() if k!='method' and v}
        delta = '--' if key=='f14' else rf"$ {a['apl']-base:+.3f}\;[{a['apl_lo']:+.3f}, {a['apl_hi']:+.3f}] $"
        switch = f"{a['switched']:.2f}" if 'switched' in a else '--'
        body.append(rf"{label} & {a['apl']:.3f} & {delta} & {a['hit']:.2f} & {a['severe']:.2f} & {switch} \\")
    return r"""\begin{table*}[!t]
\centering
\caption{Exploratory five-beam selection after the locked evaluation. Development validation only (16,643 windows, 11 blocks).}
\label{tab:exploratory_power}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrr}
\toprule
Policy & APL (dB) & $\Delta$APL vs.\ F14 [95\% range] (dB) & $\leq 3$ dB (\%) & $>10$ dB (\%) & Swapped (\%) \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabular}
\par\smallskip
\begin{minipage}{0.96\textwidth}\footnotesize
APL is the mean uncapped deficit of the best selected beam relative to the strongest logged beam. Lower is better.
Rates and APL give each scenario equal weight. Ranges use 4,000 paired block resamples within scenarios.
Swapped is the percentage of F14 lists with one beam replaced. Dashes indicate inapplicable comparisons.
\end{minipage}
\end{table*}
"""


if __name__ == '__main__':
    TABLE.write_text(render(),encoding='utf-8')
