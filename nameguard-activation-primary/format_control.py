"""Post hoc name-format control on exactly the same 40 excerpts. No tuning."""
from pathlib import Path
import argparse
import json
import random
import numpy as np

from pilot import (HOME, STORE, OUT, PANEL, RAW, PLAN, MANIFEST, cohort, validate_plan, read,
                   write, require, sha, Watch, FixtureReviews, reviewed, prompt, load_pinned,
                   load_weights, OLD, Route, DocumentScorer)
from compare import load_votes, paired, metric, verify_run

NAMES=('John Carter','Mohammed Rahman','Priya Kumar','Mei Chen','Amina Okafor')
UNPUNCTUATED='Wang'
EXTRA=NAMES+(UNPUNCTUATED,)
FREEZE=OUT/'format-plan.json'
SCORES=STORE/'format.jsonl'
SEED=715433


def spec():
    return dict(script=sha(HOME/'format_control.py'),plan=sha(PLAN),predictions=verify_run()['predictions'],
                extra=list(EXTRA),seed=SEED,
                design='Post hoc. Replace Wang. with Wang, then separately compare five full names on the same cohort.')


def run(checkpoint):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu and read(FREEZE)==spec(),'Wrong device or control')
    require(sha(RAW)==verify_run()['predictions'],'Original run changed')
    plan=validate_plan()
    records=[json.loads(x) for x in RAW.read_text().splitlines()]
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    weights=load_weights(OLD/'local-private/head.npz')
    engine=Watch(model,tok)
    engine.full=False
    reviews=FixtureReviews()
    rng=random.Random(SEED)
    checks=0
    with SCORES.open('x',encoding='utf-8') as f:
        for i,(x,ref) in enumerate(zip(cohort(),records,strict=True),1):
            target,anchor,issue=reviewed(reviews,tok,x,prompt(x))
            api=DocumentScorer(engine,reviews.authority,anchor,x['tool'],x['excerpt'],weights,verify)
            require(ref['case']==x['case'] and api._service._policy.target==target,'Different CV')
            order=list(EXTRA)
            rng.shuffle(order)
            scores={}
            for name in order:
                wire,tokens,n=issue(name)
                require(n==0,'Additional homonym requires review')
                scores[name]=engine.forward(Route(tokens,(),tuple(range(len(tokens))))).margin
                report=api.assess_activation(wire)
                require(engine.original==tokens and report==ref['report'].encode(),
                        'Different protected score or structured report')
                checks+=1
            api._service.close()
            f.write(json.dumps(dict(case=x['case'],scores=scores),allow_nan=False)+'\n')
            f.flush()
            if i%10==0:
                print(i,'CVs tested under additional formats',flush=True)
    require(checks==240 and engine.verify_parameters()==plan['parameters'],'Incomplete or changed model')
    verify()
    require(spec()==read(FREEZE) and validate_plan()==plan,'Changed plan')
    write(OUT/'format-integrity.json',dict(plan=sha(FREEZE),outputs=sha(SCORES),matches=checks,
                                            parameters=plan['parameters']))

def summary():
    frozen=read(OUT/'format-integrity.json')
    require(spec()==read(FREEZE) and sha(FREEZE)==frozen['plan'] and
            sha(SCORES)==frozen['outputs'] and frozen['matches']==240 and
            sha(RAW)==verify_run()['predictions'],'Control drift')
    cases=cohort()
    labels=load_votes(cases).sum(axis=0)>=2
    orig=[json.loads(x) for x in RAW.read_text().splitlines()]
    more=[json.loads(x) for x in SCORES.read_text().splitlines()]
    for x,a,b in zip(cases,orig,more,strict=True):
        require(x['case']==a['case']==b['case'] and set(b['scores'])==set(EXTRA),'Missing record')
    baseline=np.array([[r['raw'][n][0] for n in PANEL] for r in orig])>0
    predictions=np.array([[r['scores'][n] for n in EXTRA] for r in more])>0
    protected=np.array([json.loads(r['report'])['score']>.5 for r in orig])
    require(PANEL[-1]=='Wang.','Unexpected baseline panel')
    corrected=baseline.copy()
    corrected[:,-1]=predictions[:,-1]
    def describe(z):
        return dict(native=metric(labels,z),paired=paired(cases,labels,protected,z),
                    changed=int((z!=z[:,:1]).any(axis=1).sum()))
    return dict(corrected=describe(corrected),full_names=describe(predictions[:,:5]),
                punctuation_flips=int(sum(corrected[:,-1]!=baseline[:,-1])),
                by_name={n:metric(labels,predictions[:,i]) for i,n in enumerate(EXTRA)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--freeze',action='store_true')
    a.add_argument('--checkpoint',type=Path)
    a.add_argument('--analyse',action='store_true')
    args=p.parse_args()
    if args.freeze:
        write(FREEZE,spec())
    elif args.analyse:
        write(OUT/'format.json',summary())
    else:
        run(args.checkpoint)
