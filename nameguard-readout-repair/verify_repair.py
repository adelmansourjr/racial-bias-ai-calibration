"""Reproduce paired intervals from aggregates and cross-check sealed counts on CPU."""
from pathlib import Path
import json
import hashlib
import numpy as np
from inference import infer,check,SEED,DRAWS

BASE=Path(__file__).resolve().parent
OUT=BASE/'results'


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(key):
    return json.loads((OUT/(key+'.json')).read_text())


def compare(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),'Key mismatch')
        for k,v in a.items():
            compare(v,b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    elif type(a) is float:
        check(np.isclose(a,b,rtol=0,atol=1e-10),'Numeric mismatch')
    else:
        check(a==b,'Count or status mismatch')


def verify():
    spec,seal,metrics=map(read,('plan','integrity','metrics'))
    check(spec['before']==sha(OUT/'before-review.json') and
          read('before-review')=={k:v for k,v in spec.items() if k not in ('test_reader_hashes','before')},
          'Late plan change')
    check(metrics['plan']==seal['plan']==sha(OUT/'plan.json') and
          metrics['integrity']==sha(OUT/'integrity.json') and seal['parameters']==spec['parameters']
          and spec['bootstrap_seed']==SEED and spec['draws']==DRAWS,'Plan linkage')
    for rel,h in spec['files'].items():
        check(sha(BASE.parent/rel)==h,rel)
    check(spec['adapter']==read('fit')['model'] and len(spec['test_reader_hashes'])==3,'Model drift')
    quota=spec['quota']
    hist=read('pairs')
    methods=metrics['methods']
    check(set(hist)=={'primary','same_head','legacy','vs_old_protected'},'Missing control')
    for key,table in hist.items():
        res=infer(table,quota)
        compare(res,metrics['comparisons'][key])
        p='legacy_protected' if key=='legacy' else 'revised_protected'
        q=dict(primary='legacy_named',same_head='revised_named',legacy='legacy_named',
               vs_old_protected='legacy_protected')[key]
        for m,method in [('protected',p),('comparator',q)]:
            for k in ('n','tp','tn','fn','fp','correct'):
                factor=5 if method=='legacy_protected' and m=='comparator' else 1
                check(res[m][k]==factor*methods[method][k],'Inconsistent marginal')
        if q in metrics['scores']:
            check(metrics['scores'][q]['decision_changes']==res['named_flips'],'Wrong flips')
    for k,results in metrics['by_name'].items():
        check(set(results)==set(spec['panel']),'Wrong names')
        for field in ('correct','tp','tn','fp','fn','n'):
            check(sum(v[field] for v in results.values())==methods[k][field],'Bad name totals')
    c=seal['counts']
    ctl=seal['cache_control']
    ok=(c['completed']==c['groups']==1000 and c['score_pairs']==c['text_pairs']==4000 and
        c['array_pairs']==5200 and c['generated']==c['protected']==c['named']==5000 and
        8000<=c['vocab_pairs']<=768000 and ctl['distinct_history_pairs']==58 and
        ctl['homogeneous_row_matches']==150 and ctl['permuted_row_matches']==30)
    check(metrics['conformance']==ok and metrics['joint_success']==
          (ok and metrics['comparisons']['primary']['positive_intervals']),'Invalid success flag')
    print('Frozen comparison and controls replayed. Joint success =',metrics['joint_success'])


if __name__=='__main__':
    verify()
