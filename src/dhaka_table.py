"""Render the synthetic-only sensitivity table from public aggregate data."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT/'paper/TVT/tables/tab10_dhaka.tex'


def render():
    with (ROOT/'results/dhaka_v2/summary.csv').open() as f:
        rows = {(r['case'],r['method']):r for r in csv.DictReader(f) if r['reference']=='gps'}
    labels = dict(direct='Direct only, ideal GPS',ideal='Multipath, ideal GPS',
                  reference='Reference',gps2m='GPS error (2 m)',blockage='Direct attenuation',
                  yaw=r'Mounting error ($+7^\circ$)',combined='Combined stress',
                  reversed='Reversed panel indexing')
    body = []
    for case,label in labels.items():
        fields = [label]
        for method in ['geometry','gps','f14','robust']:
            a = rows[case,method]
            fields.extend([f"{float(a['apl']):.3f}",f"{float(a['hit']):.2f}"])
        body.append(' & '.join(fields)+r' \\')
    return r"""\begin{table*}[t]
\centering
\caption{Synthetic sensitivity only. Mean loss (dB) and coverage within 3 dB (\%) for five probes.}
\label{tab:dhaka}
\footnotesize
\begin{tabular}{lrrrrrrrr}
\toprule
Condition & \multicolumn{2}{c}{Geometry} & \multicolumn{2}{c}{GPS trajectory} & \multicolumn{2}{c}{F14} & \multicolumn{2}{c}{Guarded swap} \\
 & Loss & Coverage & Loss & Coverage & Loss & Coverage & Loss & Coverage \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabular}
\par\smallskip
\begin{minipage}{0.96\textwidth}\footnotesize
The same 32 procedural tracks are reused across conditions. Each track yields 179 overlapping predictions at a 500 ms horizon.
Reference GPS error has 0.25 m standard deviation per axis. Combined stress uses 2 m GPS error,
25 dB direct-path attenuation for 8 s and a $+7^\circ$ mounting offset. No field measurements enter this table.
\end{minipage}
\end{table*}
"""


if __name__=='__main__':
    TABLE.write_text(render(),encoding='utf8')
