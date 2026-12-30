"""Exploratory paired control after opening results. No equivalence margin specified."""
import argparse
import json
from pathlib import Path
import numpy as np
from paired import histogram, infer, export, load, check

OUT = Path(__file__).resolve().parent / 'results'
CSV = OUT / 'named_head.csv'
SUMMARY = OUT / 'isolation.json'


def extract():
    from analyse import validate, collect, SEAL, votes, cohort, read, write
    validate()
    rows, digest = collect()
    check(read(SEAL)['predictions'] == digest,'Changed predictions')
    labels = np.array(votes(cohort())).sum(axis=1) >= 2
    protected = np.array([json.loads(r['report'])['score'] > .5 for r in rows])
    visible = np.array([[values[1] > .5 for values in r['raw'].values()] for r in rows])
    h = histogram(labels,protected,visible)
    export(CSV,h)
    write(SUMMARY,summary(h))


def summary(h):
    r = infer(h)
    return {k:r[k] for k in ('gain','bootstrap_ci','paired_t_ci','balanced_gain',
                              'balanced_ci','wins','ties','losses')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true')
    if parser.parse_args().extract:
        extract()
    h = load(CSV)
    result = infer(h)
    metrics = json.loads((OUT/'metrics.json').read_text())
    for method, full in [('protected',metrics['primary']['protected']),
                         ('native',metrics['controls']['named_head'])]:
        check(all(full[k] == v for k,v in result[method].items()),'Mismatched control')
    check(result['native_flips'] == metrics['controls']['named_head_flips'],'Wrong flip count')
    expected = json.loads(SUMMARY.read_text())
    for k,v in summary(h).items():
        check(np.allclose(expected[k],v,rtol=0,atol=1e-10),'Changed isolation result')
    print(json.dumps(expected,indent=2))
