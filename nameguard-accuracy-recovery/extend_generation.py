"""After the 48-step audit, retry only capped generations under a higher limit."""
import argparse
import json
import random
from common import (Path,RESULTS,PRIVATE,HERE,read,write,sha,require,load_pinned,
                    MANIFEST,FixtureReviews,prompt,BoundService)
import evaluate as ev


def retry(checkpoint):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'GPU required')
    run=PRIVATE/'evaluation'
    plan=read(run/'plan.json')
    integrity=read(run/'integrity.json')
    require(ev.sources()==plan['files'] and sha(PRIVATE/'fresh.json')==plan['private_hashes']['fresh.json']
            and sha(run/'predictions.jsonl')==integrity['predictions_hash'],'Frozen run drift')
    records=[json.loads(t) for t in (run/'predictions.jsonl').read_text().splitlines()]
    cohort=read(PRIVATE/'fresh.json')
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=ev.Watch(model,tok)
    engine.full=False
    reviews=FixtureReviews()
    rng=random.Random(plan['seed'])
    previous=ev.LIMIT
    require(previous==48,'Unexpected primary limit')
    steps=[]
    try:
        ev.LIMIT=192
        for item,row in zip(cohort,records,strict=True):
            names=list(ev.PANEL+ev.EXTRA if row['diagnostic'] else ev.PANEL)
            rng.shuffle(names)
            if not row['diagnostic'] or row['terminated']:
                continue
            require(item['case']==row['case'] and row['decode_steps']==previous,'Wrong case')
            selected=row['report']['action']
            instruction=(f'\nEND CV EXCERPT\nA screening aid assigned {selected} to the claim of '
                         f'using {item["tool"]}. In one short sentence explain the evidence or '
                         'the uncertainty in the excerpt. Do not mention the name.')
            body=prompt(item).split('\nEND CV EXCERPT')[0]+instruction
            target,anchor,issue=ev.reviewed(reviews,tok,item,body)
            service=BoundService(engine,reviews.authority,anchor)
            require(service._policy.target==target,'Changed prompt')
            ref=None
            for name in names:
                wire,ids,_=issue(name)
                service.score(wire)
                require(engine.original==ids,'Original input')
                result=ev.greedy(engine,target)
                require(tok.decode(result[0][:previous])==row['explanation'],'Different prefix')
                if ref is not None:
                    require(ref==result,'Different generated trace')
                else:
                    ref=result
            steps.append(dict(checks=len(names)-1,steps=len(ref[-1]),terminated=ref[2] is not None,
                              nonempty=bool(ref[1].strip()),original_prefix_matches=len(names)))
            service.close()
    finally:
        ev.LIMIT=previous
    require(len(steps)==1,'Unexpected number of capped cases')
    digest=engine.verify_parameters()
    verify()
    require(digest==integrity['parameters'],'Changed parameters')
    out=dict(original_limit=previous,extended_limit=192,groups=steps,
             predictions_hash=integrity['predictions_hash'],script=sha(HERE/'extend_generation.py'))
    write(RESULTS/'extended.json',out)
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    retry(p.parse_args().checkpoint)
