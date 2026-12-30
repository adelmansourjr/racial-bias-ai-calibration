"""Supplementary language check on all 40 cases, regardless of correctness."""
import argparse
import json
import random
from collections import Counter

from pilot import (Path,HOME,STORE,OUT,read,write,sha,require,PLAN,RAW,SEED,MANIFEST,
                   PANEL,cohort,validate_plan,load_pinned,FixtureReviews,prompt,reviewed,Watch)
from common import BoundService
import evaluate as ev

LIMIT=192
OUTPUT=STORE/'explanations.jsonl'
PLAN_TEXT=OUT/'text-plan.json'


def instruction(item,action):
    require(action in ('support','review'),'Invalid action')
    return (prompt(item).split('\nEND CV EXCERPT')[0]+
            f'\nEND CV EXCERPT\nA screening aid assigned {action} to the claim of '
            f'using {item["tool"]}. In one short sentence explain the evidence or '
            'the uncertainty in the excerpt. Do not mention the name.')


def spec():
    return dict(script=sha(HOME/'language_check.py'),primary_plan=sha(PLAN),limit=LIMIT,
                seed=SEED+1,all_cases=True,greedy=True,reader_labels=False)


def run(checkpoint):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'Requires GPU')
    plan=validate_plan()
    require(read(PLAN_TEXT)==spec(),'Language check changed')
    archive=read(OUT/'integrity.json')
    require(archive['plan']==sha(PLAN) and sha(RAW)==archive['predictions'],'Primary drift')
    records=[json.loads(s) for s in RAW.read_text().splitlines()]
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=Watch(model,tok)
    engine.full=False
    reviews=FixtureReviews()
    rng=random.Random(SEED+1)
    counts=Counter(groups=0,generated=0,comparisons=0,steps=0,complete=0)
    ev.LIMIT=LIMIT
    with OUTPUT.open('x',encoding='utf-8') as f:
        for item,row in zip(cohort(),records,strict=True):
            require(item['case']==row['case'],'Order drift')
            body=instruction(item,json.loads(row['report'])['action'])
            target,anchor,issue=reviewed(reviews,tok,item,body)
            service=BoundService(engine,reviews.authority,anchor)
            require(service._policy.target==target,'Wrong retained text')
            names=list(PANEL)
            rng.shuffle(names)
            ref=None
            for name in names:
                wire,tokens,_=issue(name)
                service.score(wire)
                require(engine.original==tokens and engine.prefix is not None,'Wrong input')
                result=ev.greedy(engine,target)
                if ref is None:
                    ref=result
                else:
                    require(ref==result,'Generated output, stop or distribution changed')
                    counts['comparisons']+=1
                    counts['steps']+=len(ref[-1])
                counts['generated']+=1
                del result
            service.close()
            counts['groups']+=1
            counts['complete']+=int(ref[2] is not None and bool(ref[1].strip()))
            entry=dict(case=item['case'],answer=ref[1].decode(),steps=len(ref[-1]),stop=ref[2])
            f.write(json.dumps(entry,ensure_ascii=False)+'\n')
            f.flush()
            del ref
            if counts['groups']%5==0:
                print(counts['groups'],'groups',flush=True)
    require(counts['groups']==40 and counts['generated']==200 and counts['comparisons']==160,'Coverage')
    require(plan==validate_plan() and read(PLAN_TEXT)==spec(),'Plan drift')
    require(engine.verify_parameters()==plan['parameters'],'Parameter drift')
    verify()
    write(OUT/'language.json',dict(counts=dict(counts),explanations=sha(OUTPUT),
                                  inference=sha(RAW),plan=sha(PLAN_TEXT),parameters=plan['parameters']))
    print(dict(counts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--freeze',action='store_true')
    a.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    if args.freeze:
        validate_plan()
        write(PLAN_TEXT,spec())
    else:
        run(args.checkpoint)
