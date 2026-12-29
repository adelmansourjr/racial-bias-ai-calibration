"""Additional descriptive diagnostics, separate from the primary protocol."""
import itertools
import json
from collections import Counter
import numpy as np
from common import HERE, RESULTS, PRIVATE, sha, read, require, write
import importlib.util


def local_analysis():
    # A sibling project also provides an analyze.py, so resolve the exact path.
    spec=importlib.util.spec_from_file_location('readout_analysis',HERE/'analyze.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_analysis=local_analysis()
references,PANEL=_analysis.references,_analysis.PANEL


def bounds(deltas):
    """Toggling a contested binary reference negates that CV's correctness gap."""
    x=np.array(deltas,dtype=int)
    return int(-np.abs(x).sum()),int(np.abs(x).sum())


def flips_to_nonpositive(deltas):
    """Smallest number of binary reference changes that removes a positive gap."""
    values=[int(x) for x in deltas]
    remaining=sum(values)
    if remaining<=0:
        return 0
    for k,d in enumerate(sorted(values,reverse=True),start=1):
        remaining-=2*d
        if remaining<=0:
            return k
    raise ArithmeticError('Impossible sign reversal')


def compute():
    metrics=read(RESULTS/'metrics.json')
    path=PRIVATE/'evaluation/predictions.jsonl'
    require(sha(path)==metrics['integrity']['predictions_hash'],'Unexpected predictions')
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    cohort=read(PRIVATE/'fresh.json')
    require(len(rows)==len(cohort)==160 and [r['case'] for r in rows]==[c['case'] for c in cohort],
            'Wrong CVs')
    v=references(cohort)
    contested=v.max(axis=1)!=v.min(axis=1)
    require(contested.sum()==8,'Unplanned reference set')
    y=v.sum(axis=1)>=2
    z=np.array([[r['native'][p] for p in PANEL] for r in rows])
    pred=np.array([r['report']['action']=='support' for r in rows])
    native=z[:,:,0]>0
    d=5*(pred==y).astype(int)-(native==y[:,None]).sum(axis=1)
    fixed=int(d[~contested].sum())
    hist=Counter(int(x) for x in d[contested])
    lo,hi=bounds(d[contested])
    diffs=[]
    for signs in itertools.product((-1,1),repeat=8):
        diffs.append(fixed+int(np.dot(d[contested],signs)))
    require((min(diffs),max(diffs))==(fixed+lo,fixed+hi),'Extrema calculation failed')
    require(np.isclose(d.mean()/5,metrics['contrasts']['combined_minus_native']['gap']),'Wrong comparison')
    changed=lambda a:int((a!=a[:,0:1]).any(axis=1).sum())
    return dict(script=sha(HERE/'sensitivity.py'),metrics=sha(RESULTS/'metrics.json'),
        fixed_gap_in_fifths=fixed,disputed_histogram={str(k):v for k,v in sorted(hist.items())},
        assignments=len(diffs),gap_range=[min(diffs)/800,max(diffs)/800],
        unrestricted_flips_for_nonpositive_gap=flips_to_nonpositive(d),
        native_margin_changes=changed(z[:,:,0]),transferred_score_changes=changed(z[:,:,1]),
        distinct_protected_scores=len({p['score'] for p in rows}),
        reports_with_quote=sum(p['report']['quote'] is not None for p in rows),
        description='Exploratory stress test. Keep unanimous labels fixed. Exhaust all binary labels for disputed CVs.')


if __name__=='__main__':
    result=compute()
    print(result)
    write(RESULTS/'sensitivity.json',result)
