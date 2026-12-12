"""Independent implementation using only Python's standard library and public CSVs."""
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'results/review_v2'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def mean(values):
    values = list(values)
    return math.fsum(values)/len(values)


def weighted(rows, key):
    return math.fsum(float(r['n'])*float(r[key]) for r in rows)/sum(int(r['n']) for r in rows)


def macro(rows, key):
    return mean(weighted([r for r in rows if int(r['s']) == s], key)
                for s in range(36, 40))


def close(a, b):
    if not math.isclose(float(a), float(b), abs_tol=3e-6):
        raise ValueError((a,b))


def distribution(group, key):
    # Each histogram represents n! / product(k!) ordered samples.
    n = len(group)
    dist = Counter()
    for sample in itertools.combinations_with_replacement(range(n), n):
        count = math.factorial(n)//math.prod(math.factorial(k) for k in Counter(sample).values())
        dist[weighted([group[i] for i in sample], key)] += count
    assert sum(dist.values()) == n**n
    return dist


def exact_range(rows, key):
    tables = [distribution([r for r in rows if int(r['s']) == s], key) for s in range(36,40)]
    outcomes = sorted((mean(pair[0] for pair in v), math.prod(pair[1] for pair in v))
                      for v in itertools.product(*(d.items() for d in tables)))
    total = sum(n for _,n in outcomes)
    def quantile(numerator):
        mass = 0
        for x, n in outcomes:
            mass += n
            if 40*mass >= numerator*total:
                return x
    return [quantile(1),quantile(39),total]


def locked():
    report = {}
    for split, num, count in [('test',13,19631),('calib',11,14025)]:
        rows = [r for r in read(DATA/'replay.csv') if r['split']==split]
        assert len(rows) == num and sum(int(r['n']) for r in rows) == count
        assert len(set((r['s'],r['block']) for r in rows)) == num
        for r in rows:
            n, excluded = int(r['n']), int(r['excluded'])
            close(r['ceiling'], 100*(1-excluded/n))
            close((float(r['f14'])-float(r['gps']))*n/100,
                  float(r['f14_rescue'])+float(r['f14_inside_gain'])-float(r['f14_damage']))
            r['contrast'] = float(r['f14'])-float(r['ceiling'])
            r['control'] = float(r['f14'])-float(r['fixed'])
        reference = read(ROOT/f'results/locked_eval_v1/{split}_summary.csv')
        for key, label in [('gps','gps_shift9'),('fixed','const_rescue_1'),('f14','f14_power_aware_f11')]:
            ref, = [r for r in reference if r['method']==label]
            close(macro(rows,key),ref['hit_3db'])
            close(macro(rows,key+'_db'),ref['apl_db'])
        for r in read(ROOT/f'results/locked_eval_v1/{split}_scenarios.csv'):
            if r['method']=='f14_power_aware_f11':
                close(r['excluded'],sum(int(b['excluded']) for b in rows if b['s']==r['scenario']))
        report[split] = dict(lead=macro(rows,'contrast'), exact_ceiling=exact_range(rows,'contrast'),
                             exact_fixed=exact_range(rows,'control'))
    return report


def development():
    rows = read(DATA/'development_blocks.csv')
    refs = [r for r in read(DATA/'development.csv') if r['stat']=='mean']
    assert len(refs)==len({r['method'] for r in rows})==10
    for ref in refs:
        method = ref['method']
        part = [r for r in rows if r['method']==method]
        seeds = {r['seed'] for r in part}
        multiple = method in ('ce','rank','f14') or method.startswith('forest_')
        assert seeds == ({'7','42','218'} if multiple else {'0'})
        for seed in seeds:
            sub = [r for r in part if r['seed']==seed]
            assert sum(int(r['n']) for r in sub)==16643 and len(sub)==11
            assert len({(r['s'],r['block']) for r in sub})==11
        for key in ['hit','apl','severe']:
            close(mean(macro([r for r in part if r['seed']==seed],key) for seed in seeds),ref[key])
    checks = read(DATA/'verified.csv')
    assert len(checks)==24
    for arm, s, seed in itertools.product(['ce','rank'],range(36,40),[218,42,7]):
        receipt = json.loads((DATA/f'{arm}_{s}_{seed}.json').read_text())
        row, = [r for r in checks if (r['arm'],int(r['s']),int(r['seed']))==(arm,s,seed)]
        assert int(row['best']) == receipt['best'] and int(row['epochs']) == len(receipt['history'])
        best, epoch = math.inf, 0
        for k, (train, val) in enumerate(receipt['history'],1):
            assert math.isfinite(train) and math.isfinite(val)
            if val < best-.001:
                epoch, best = k, val
            if k-epoch >= 3:
                assert k==len(receipt['history'])
        assert epoch==receipt['best'] and k<=30 and (k==30 or k-epoch==3)
        assert receipt['stopped']==(k-epoch==3)
    assert sum(int(r['replayed']) for r in checks)==6*15931
    exchange = read(DATA/'exchange.csv')
    for r in exchange:
        close(r['realized'],float(r['gain'])-float(r['joint'])+float(r['overlap']))
        assert float(r['joint'])>=float(r['single_sum'])-1e-6
    subset = [r for r in exchange if r['swaps']=='2' and r['utility']=='capped']
    assert sum(int(r['n']) for r in subset)==3739
    assert sum(int(r['hidden']) for r in subset)==63
    timing = read(DATA/'timing.csv')
    assert sum(int(r['checked']) for r in timing if r['method']=='f14')==15931
    return dict(methods=len(refs), runs=24)


if __name__ == '__main__':
    print(json.dumps(dict(**locked(),development=development()),indent=2))
