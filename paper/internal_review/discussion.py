"""Build a neutral discussion copy from the documented internal source."""
import argparse
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CURRENT = HERE.parent/'deliverables/current'


def build(dest):
    dest = dest.resolve()
    if not dest.is_relative_to(ROOT) or dest in (ROOT, HERE):
        raise ValueError('Use a dedicated output directory inside this repository')
    if any(p.is_symlink() or not p.resolve().is_relative_to(ROOT)
           for p in dest.glob('*')):
        raise ValueError('Refusing to write through linked outputs')
    dest.mkdir(parents=True, exist_ok=True)
    raw = (HERE/'research.tex').read_text(encoding='utf8')
    raw = raw.replace('AI-generated internal research draft for discussion only', 'Manuscript for discussion')
    raw = raw.replace(r'AI-generated research draft \quad Internal review only','Five-probe beam forecasting')
    raw = raw.replace(r'Five-probe beam forecasting \quad Internal review only','Vehicle-to-vehicle communications')
    raw = raw[:raw.index(r'\section*{Draft provenance}')]+raw[raw.index(r'\bibliographystyle'):]
    files = ['DeepSense-V2V.tex','references.bib','controls.tex','blocks.pdf','ceiling.pdf',
             'pipeline.pdf','features.tex','posthoc.tex','followup.tex','delayed.tex','selection.tex','sensitivity.pdf']
    (dest/files[0]).write_text(raw,encoding='utf8')
    with ZipFile(dest/'DeepSense-V2V-source.zip','w',ZIP_DEFLATED) as archive:
        for name in files:
            if name!=files[0]:
                shutil.copyfile(HERE/name,dest/name)
            archive.write(dest/name,name)
    subprocess.run(['tectonic',files[0]],cwd=dest,check=True)
    for name in ['supplement.tex','stress.pdf','supplement.pdf','scenario_tradeoff.pdf','joint.tex','age.tex','frontier.pdf']:
        shutil.copyfile(HERE/name,dest/name)
    with ZipFile(dest/'Supplement-source.zip','w',ZIP_DEFLATED) as archive:
        for name in ('supplement.tex','stress.pdf','scenario_tradeoff.pdf','joint.tex','age.tex','frontier.pdf'):
            archive.write(dest/name,name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest',type=Path,nargs='?',default=CURRENT)
    build(parser.parse_args().dest)
