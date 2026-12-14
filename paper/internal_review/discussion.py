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
    files = ['DeepSense-V2V.tex','references.bib','heading.tex','feedback.tex','rows8.tex',
             'feedback.pdf','pipeline.pdf','features.tex']
    (dest/files[0]).write_text(raw,encoding='utf8')
    with ZipFile(dest/'DeepSense-V2V-source.zip','w',ZIP_DEFLATED) as archive:
        for name in files:
            if name!=files[0]:
                shutil.copyfile(HERE/name,dest/name)
            archive.write(dest/name,name)
    subprocess.run(['tectonic',files[0]],cwd=dest,check=True)
    extra=['supplement.tex','stress.pdf','scenario_tradeoff.pdf','joint.tex','age.tex',
           'frontier.pdf','historical.tex','controls.tex','posthoc.tex','followup.tex',
           'diagnostics.tex','mechanism_rows.tex','references.bib','delayed.tex','selection.tex',
           'sensitivity.pdf','mechanism.tex','influence.pdf','original.tex','blocks.pdf','ceiling.pdf',
           'feedback_extra.tex','all8.tex']
    with ZipFile(dest/'Supplement-source.zip','w',ZIP_DEFLATED) as archive:
        for name in extra:
            shutil.copyfile(HERE/name,dest/name)
            archive.write(dest/name,name)
    shutil.copyfile(HERE/'supplement.pdf',dest/'supplement.pdf')
    with ZipFile(dest/'Peer-review.zip','w',ZIP_DEFLATED) as archive:
        for name in ('DeepSense-V2V.pdf','supplement.pdf','REVIEW.md'):
            archive.write(dest/name if name!='REVIEW.md' else HERE/name,name)
    shutil.copyfile(HERE/'REVIEW.md',dest/'REVIEW.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest',type=Path,nargs='?',default=CURRENT)
    build(parser.parse_args().dest)
