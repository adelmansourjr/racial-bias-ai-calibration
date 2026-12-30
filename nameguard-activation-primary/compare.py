"""Compare readout and native decisions after sealing predictions and blinded references."""
from collections import defaultdict
import json
import numpy as np
from cohort import HOME, STORE, OUT, TOOLS, match_skill, read, write, require, sha
from pilot import PANEL, RAW, PLAN, cohort, validate_plan
import importlib.util

spec=importlib.util.spec_from_file_location("pilot_paired_stats",HOME/'paired_stats.py')
paired_module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired_module)
paired_summary=paired_module.paired_summary
from recovery_service import activation_report
from stats import metric, rates

METRICS=OUT/'metrics.json'


def unique(items):
    require(len(items)==len(dict(items)),'Duplicate key')
    return dict(items)


def load_votes(items):
    plan=validate_plan()
    require(plan['reference']=='three_blinded_AI_readers','Reader type')
    paths=[STORE/f'reader{i}.json' for i in (1,2,3)]
    require([sha(p) for p in paths]==plan['readers'],'Reference drift')
    by_reader=[]
    for p in paths:
        r=json.loads(p.read_text(encoding='utf-8'),object_pairs_hook=unique)
        require(set(r)=={x['case'] for x in items},'Incomplete votes')
        for x in items:
            q=r[x['case']]
            require(type(q) is str and (not q or
                    (q in x['excerpt'] and match_skill(x['tool']).search(q))),'Quote provenance')
        by_reader.append([bool(r[x['case']]) for x in items])
    return np.array(by_reader,dtype=bool)


def paired(cases, labels, primary, native):
    require(primary.shape==labels.shape==(40,) and native.shape==(40,5),'Panel or target mismatch')
    by_cell=defaultdict(list)
    for x,y,a,b in zip(cases,labels,primary,native,strict=True):
        key=x['tool'] + ('/cue' if x['near'] else '/other')
        by_cell[key].append(5*int(a==y)-int(sum(b==y)))
    # No source, tool or record identifiers in public pairs.
    pairs=sorted(sorted(v) for v in by_cell.values())
    cells={f's{i:02d}':v for i,v in enumerate(pairs)}
    return dict(cells=cells,**paired_summary(cells))


def superiority(comparison):
    return all(comparison[k] is not None and comparison[k][0]>0 for k in ('ci95','ci95_pooled'))


def verify_run():
    p=validate_plan()
    r=read(OUT/'integrity.json')
    require(r['plan']==sha(PLAN) and r['verified_parameters']==p['parameters'],'Invalid model or plan')
    require(r['counts']==dict(native=200,protected=200,pairs=160,arrays=1360,matches=14),
            'Missing variants or stage comparisons')
    return r

def compute():
    items=cohort()
    readers=load_votes(items)
    evidence=verify_run()
    require(sha(RAW)==evidence['predictions'],'Prediction file drift')
    pred=[json.loads(s,object_pairs_hook=unique) for s in RAW.read_text().splitlines()]
    require(len(pred)==40,'Wrong record count')
    scores=[]
    seen=set()
    for x,row in zip(items,pred,strict=True):
        require(row['case']==x['case'] and set(row['raw'])==set(PANEL),'Record or panel mismatch')
        require(row['full']==(x['tool'] not in seen),'Layer audit subset mismatch')
        seen.add(x['tool'])
        s=json.loads(row['report'])['score']
        require(activation_report(x,s).decode()==row['report'],'Report drift')
        scores.append(s)
    native=np.array([[r['raw'][n] for n in PANEL] for r in pred])
    ab=np.array([r['ab'] for r in pred])
    require(native.shape==(40,5,2) and ab.shape==(40,2) and np.isfinite(native).all()
            and np.isfinite(ab).all(),'Nonfinite or missing score')
    votes=readers.sum(axis=0)
    labels=votes>=2
    arms=dict(activation=np.array(scores)>.5,native=native[:,:,0]>0,named_head=native[:,:,1]>.5,
              protected_ab=ab[:,0]>ab[:,1],refer_all=np.zeros_like(labels))
    change=lambda x:int((x!=x[:,:1]).any(axis=1).sum())
    comparison=paired(items,labels,arms['activation'],arms['native'])
    agree=np.bincount(votes,minlength=4).tolist()
    return dict(reference='three_blinded_AI_readers',votes=agree,unanimous=agree[0]+agree[3],
        results={arm:metric(labels,val) for arm,val in arms.items()},
        primary=comparison,superiority=superiority(comparison),
        individual=[{k:metric(ys,arms[k]) for k in ('activation','native')} for ys in readers],
        by_name={name:metric(labels,arms['native'][:,i]) for i,name in enumerate(PANEL)},
        distinct_scores=len(set(scores)),
        changes=dict(native_decision=change(arms['native']),native_margin=change(native[:,:,0]),
                     transferred_score=change(native[:,:,1]),transferred_decision=change(arms['named_head']),
                     protected_score=0,protected_decision=0,protected_explanation=0),
        provenance=dict(script=sha(HOME/'compare.py'),integrity=sha(OUT/'integrity.json')))


if __name__=='__main__':
    data=compute()
    write(METRICS,data)
    for k,v in data['results'].items():
        print(k,v)
    print({k:v for k,v in data['primary'].items() if k!='cells'})
    print(data['changes'],data['votes'],data['superiority'])
