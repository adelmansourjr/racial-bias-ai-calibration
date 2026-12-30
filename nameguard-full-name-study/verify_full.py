"""CPU replay from the published paired histogram and aggregate audit records."""
import hashlib
import json
import math
from pathlib import Path

from paired import check, infer, load, conform, DRAWS, SEED, SIZE

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
PIN = '6f8f8103a6da533ba1c777de201d4e263164dd03108966c078d8267bee917012'
FIELDS = ('tp','tn','fp','fn','correct','n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(key):
    return json.loads((OUT / (key+'.json')).read_text())


def compare(expected, actual):
    if isinstance(expected,dict):
        check(set(actual) == set(expected), 'Bad keys')
        for k,v in expected.items():
            compare(v,actual[k])
    elif isinstance(expected,list):
        for a,b in zip(expected,actual,strict=True):
            compare(a,b)
    elif type(expected) is float:
        check(math.isclose(expected,actual,abs_tol=1e-11,rel_tol=1e-11), 'Numerical mismatch')
    else:
        check(expected == actual, 'Count or status mismatch')


def reconcile(parts,total):
    for k in FIELDS:
        check(sum(item[k] for item in parts) == total[k], 'Bad marginal total')


def main():
    plan = read('plan')
    check(sha(OUT/'plan.json') == PIN, 'Unrecognised plan')
    check(plan['bootstrap'] == dict(draws=DRAWS, seed=SEED, unit='CV', paired=True)
          and plan['cases'] == SIZE and plan['sample'] == read('sampling'), 'Plan mismatch')
    for k,v in plan['files'].items():
        check(sha(HERE.parent / k) == v, f'Changed source file {k}')
    cache, seal, metrics = read('cache_control'), read('integrity'), read('metrics')
    check(cache['plan'] == seal['plan'] == metrics['plan'] == PIN
          and cache['verified_parameters'] == seal['verified_parameters'] == plan['parameters']
          and seal['batch_control'] is True and cache['passed'] is True
          and sha(HERE/'check_decode.py') == cache['diagnostic']
          and sha(OUT/'integrity.json') == metrics['seal'], 'Audit linkage mismatch')
    cc = cache['counts']
    check([cc[k] for k in ('permuted_row_matches','homogeneous_row_matches',
                            'distinct_history_pairs','duplicate_history_pairs')] == [30,150,58,2],
          'Incomplete cache checks')
    primary = infer(load(OUT/'paired.csv'))
    compare(primary,metrics['primary'])
    ok = conform(seal['counts'])
    check(ok == metrics['conformance'] and metrics['joint_success'] ==
          (ok and primary['statistical_criterion']), 'Invalid success claim')
    check(sum(metrics['completion']['stop_counts'].values()) == SIZE, 'Decode count')
    if ok:
        check(metrics['completion']['nonempty'] == SIZE and
              set(metrics['completion']['stop_counts']) <= {'151643','151645'}, 'EOS mismatch')
    ref = metrics['reference']
    v0,v1,v2,v3 = ref['vote_histogram']
    check(v0+v1 == primary['negative'] and v2+v3 == primary['positive']
          and v0+v3 == ref['unanimous'], 'Reference totals')
    check(sum(z['positive'] for z in ref['reader_comparisons']) == v1+2*v2+3*v3,
          'Reader totals')
    for key in ('by_cue','by_tool'):
        groups = list(metrics[key].values())
        for method in ('protected','native'):
            reconcile([r[method] for r in groups],primary[method])
        check(sum(r['native_flips'] for r in groups) == primary['native_flips'],'Bad flip totals')
    for t,n in plan['sample']['tools'].items():
        check(metrics['by_tool'][t]['n'] == n, 'Wrong sampling count')
        for method in ('protected','native'):
            reconcile([metrics[k][t][method] for k in ('by_tool','without_tool')],primary[method])
    for key,target in [('native_by_name',primary['native']),
                       ('named_head_by_name',metrics['controls']['named_head'])]:
        check(set(metrics[key]) == set(plan['panel']), 'Incorrect names')
        reconcile(metrics[key].values(),target)
    print('Paired inference reproduced on 825 CVs. Joint success =',metrics['joint_success'])


if __name__ == '__main__':
    main()
