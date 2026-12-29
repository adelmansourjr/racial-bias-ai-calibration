"""Exploratory post-run analysis of the secondary readout. No tuning or refitting."""
import json
import numpy as np
from common import RESULTS,PRIVATE,HERE,read,require,write,sha
from evaluate import PANEL
from sensitivity import references
from exact import distribution
from stats import histogram,paired


def simultaneous(hist):
    """Bonferroni percentiles for the six reported contrasts, alpha/(2*6)=1/240."""
    mass=distribution(hist.values())
    c=0
    bounds=[]
    for d,n in sorted(mass.items()):
        c+=n
        if not bounds and 240*c>=8**160:
            bounds.append(d/800)
        if 240*c>=239*8**160:
            bounds.append(d/800)
            return bounds
    raise ValueError('Invalid mass')


def compute():
    path=PRIVATE/'evaluation/predictions.jsonl'
    report=read(RESULTS/'metrics.json')
    require(sha(path)==report['integrity']['predictions_hash'],'Primary drift')
    pred=[json.loads(x) for x in path.read_text().splitlines()]
    cases=read(PRIVATE/'fresh.json')
    require([p['case'] for p in pred]==[c['case'] for c in cases],'Order mismatch')
    y=references(cases).sum(axis=1)>=2
    groups=[x['tool']+('/cue' if x['near'] else '/other') for x in cases]
    a=np.array([r['score']>.5 for r in pred])
    t=np.array([[r['native'][name][1]>.5 for name in PANEL] for r in pred])
    primary=np.array([r['report']['action']=='support' for r in pred])
    h=histogram(y,a,t,groups)
    return dict(script=sha(HERE/'diagnostics.py'), metrics=sha(RESULTS/'metrics.json'),
        bonferroni={k:simultaneous(v['histogram']) for k,v in report['contrasts'].items()},
        activation_minus_transferred=dict(histogram=h,**paired(h)),
        changed_to_support=dict(correct=int((a&~primary&y).sum()),incorrect=int((a&~primary&~y).sum())),
        changed_to_review=dict(correct=int((~a&primary&~y).sum()),incorrect=int((~a&primary&y).sum())))


if __name__=='__main__':
    result=compute()
    write(RESULTS/'diagnostics.json',result)
    result['activation_minus_transferred'].pop('histogram')
    print(result)
