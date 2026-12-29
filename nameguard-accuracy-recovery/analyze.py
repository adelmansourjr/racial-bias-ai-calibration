"""Post-inference comparison to three separate, output-blinded reference readings."""
import argparse
import struct
import numpy as np
from common import *
from evaluate import PANEL, EXTRA, sources
from readout import explain
from sample import match_skill
from stats import agreement, histogram, paired, metric
from select_fresh import TOOLS


def references(cohort):
    votes=[]
    for i in (1,2,3):
        reader=read(PRIVATE/f'reader{i}.json')
        require(set(reader)=={x['case'] for x in cohort},'Missing label')
        for item in cohort:
            q=reader[item['case']]
            require(type(q) is str and q in item['excerpt'] and (not q or match_skill(item['tool']).search(q)),
                    'Missing evidence text')
        votes.append([bool(reader[x['case']]) for x in cohort])
    return np.array(votes,dtype=bool).T


def compute(path):
    plan=read(path/'plan.json')
    integrity=read(path/'integrity.json')
    require(plan['files']==sources() and plan['before_inference'],'Unfrozen sources')
    require(plan['seed']==30831 and tuple(plan['primary'])==PANEL and
            tuple(plan['additional'])==EXTRA,'Wrong panel or seed')
    require(set(plan['private_hashes'])=={'fresh.json','packet.json','head.npz','reader1.json',
                                         'reader2.json','reader3.json'},'Incomplete file checks')
    require(integrity['checkpoint_verified'] and integrity['parameters']==read(MANIFEST)['parameter_digest'],
            'Pinned model mismatch')
    require(sha(PRIVATE/'head.npz')==read(RESULTS/'development.json')['head_sha256'],'Head drift')
    require(all(sha(PRIVATE/n)==h for n,h in plan['private_hashes'].items()),'Private file mismatch')
    require(sha(path/'predictions.jsonl')==integrity['predictions_hash'],'Prediction drift')
    cohort=read(PRIVATE/'fresh.json')
    require(read(PRIVATE/'packet.json')==[{k:r[k] for k in ('case','tool','excerpt')} for r in cohort],
            'Readers received different inputs')
    require(read(RESULTS/'sampling.json')['cohort_hash']==sha(PRIVATE/'fresh.json'),'Sampling drift')
    pred=[json.loads(s) for s in (path/'predictions.jsonl').read_text().splitlines()]
    require(len(cohort)==len(pred)==160 and len({r['case'] for r in pred})==160,'Row count')
    seen=set()
    for x,p in zip(cohort,pred,strict=True):
        require(x['case']==p['case'],'Pair order')
        cell=x['tool'],x['near']
        require(p['diagnostic']==(cell not in seen),'Wrong diagnostic split')
        seen.add(cell)
        require(set(p['native'])==set(PANEL+EXTRA if p['diagnostic'] else PANEL),'Name coverage')
        require(json.loads(explain(x,p['score']))==p['report'],'Decision or explanation drift')
        if p['diagnostic']:
            require(1<=p['decode_steps']<=48 and (p['terminated'] or p['decode_steps']==48),
                    'Invalid generation or truncation')
    c=integrity['counts']
    require(c.get('terminated_groups',0)==sum(bool(p['terminated'] and p['explanation'].strip())
                                         for p in pred if p['diagnostic']),'Wrong generation count')
    require(c['requests']==840 and c['extra_name_checks']==680 and c['equal_cv']==160
            and c['generated_groups']==20 and c['generations']==140 and c['native_direct_vocab']==140
            and c['array_checks']==120*31+140*4
            and c['decode_step_checks']==6*sum(p.get('decode_steps',0) for p in pred),'Incorrect trace counts')
    votes=references(cohort)
    y=votes.sum(axis=1)>=2
    raw=np.array([[p['native'][n][0] for n in PANEL] for p in pred])
    nr=np.array([[p['native'][n][1] for n in PANEL] for p in pred])
    s=np.array([p['score'] for p in pred])
    m=np.array([p['original'] for p in pred])
    rule=np.array([p['report']['rule'] for p in pred])
    outcome=np.array([p['report']['action']=='support' for p in pred])
    require(np.array_equal(outcome,(s>.65)|rule),'Rule mismatch')
    require(np.isfinite(raw).all() and np.isfinite(nr).all() and np.isfinite(m).all(),'Bad score')
    arms=dict(review_all=np.zeros_like(y),native=raw>0,original=m>0,threshold=m>.5,rule=rule,
              activation=s>.5,strict_activation=s>.65,block24=np.array([p['block24']>.5 for p in pred]),
              combined=outcome,native_activation=nr>.5,native_combined=(nr>.65)|rule[:,None])
    strata=[r['tool']+('/cue' if r['near'] else '/other') for r in cohort]
    tools=np.array([x['tool'] for x in cohort])
    require(len(seen)==20 and set(tools)==set(TOOLS),'Tool mismatch')
    tables={name:metric(y,val) for name,val in arms.items()}
    contrasts={}
    for left,right in [('combined','native'),('combined','original'),('combined','rule'),
                       ('activation','native'),('combined','native_combined'),('original','native')]:
        hist=histogram(y,arms[left],arms[right],strata)
        contrasts[left+'_minus_'+right]=dict(histogram=hist,**paired(hist))
    def summary(mask):
        return {k:metric(y[mask],arms[k][mask]) for k in ('combined','native','original','activation','rule')}
    readers=[{k:metric(votes[:,i],arms[k]) for k in ('native','combined','activation','original','rule')}
             for i in range(3)]
    known=np.isin(tools,TOOLS[:6])
    by_tool={t:summary(tools==t) for t in TOOLS}
    without={t:metric(y[tools!=t],outcome[tools!=t])['accuracy']-
               metric(y[tools!=t],arms['native'][tools!=t])['accuracy'] for t in TOOLS}
    variation={k:int(np.any(a!=a[:,0:1],axis=1).sum()) for k,a in arms.items() if a.ndim==2}
    return dict(analysis_files={name:sha(HERE/name) for name in ('analyze.py','stats.py')},
        results=tables,contrasts=contrasts,reader_agreement=agreement(votes),
        by_reader=readers,by_tool=by_tool,without_one_tool=without,
        previously_seen_tools=summary(known),new_tools=summary(~known),
        unanimous_only=summary(votes.max(axis=1)==votes.min(axis=1)),
        by_name={n:metric(y,raw[:,i]>0) for i,n in enumerate(PANEL)},
        native_variation=variation,additional_positives=int((outcome&~rule).sum()),
        extras_correct=int((outcome&~rule&y).sum()),integrity=integrity)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=PRIVATE/'evaluation')
    p.add_argument('--out',type=Path,default=RESULTS/'metrics.json')
    args=p.parse_args()
    report=compute(args.run)
    write(args.out,report)
    for k,v in report['results'].items():
        print(k,v)
    for k,v in report['contrasts'].items():
        print(k, v['gap'],v['ci95'])
    print(report['reader_agreement'],report['native_variation'],report['without_one_tool'])
