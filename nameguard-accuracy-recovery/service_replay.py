"""Secondary deployment-path check. One extra synthetic name per frozen CV."""
import argparse
import itertools
import random
import json
from pathlib import Path
from common import (PRIVATE,RESULTS,HERE,read,write,require,sha,load_pinned,MANIFEST,
                    Features,FixtureReviews,prompt)
from evaluate import reviewed, PANEL, EXTRA, sources
from recovery_service import DocumentScorer,load_weights,activation_report

GIVEN=('Le\u0301onie','Zainab','Dae-hyun','Amélie','Aarav','Efe','Yuki','Noura','Jiří','Saoirse')
FAMILY=('Okafor','Sato','Rossi','Al-Hassan','O’Connell','Kowalska','Nguyễn','Silva',
        'Yılmaz','van Dijk','Sánchez','Khan','Petrova','Chen','Das','Ndlovu')


def variants():
    panel=[' '.join(pair) for pair in itertools.product(GIVEN,FAMILY)]
    require(len(set(panel))==160 and set(panel).isdisjoint(PANEL+EXTRA),'Secondary names')
    random.Random(30833).shuffle(panel)
    return panel


def replay(checkpoint):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'GPU required')
    run=PRIVATE/'evaluation'
    plan=read(run/'plan.json')
    integrity=read(run/'integrity.json')
    require(plan['files']==sources() and sha(PRIVATE/'fresh.json')==plan['private_hashes']['fresh.json']
            and sha(PRIVATE/'head.npz')==plan['private_hashes']['head.npz']
            and sha(run/'predictions.jsonl')==integrity['predictions_hash'],'Primary run changed')
    cases=read(PRIVATE/'fresh.json')
    rows=[json.loads(x) for x in (run/'predictions.jsonl').read_text().splitlines()]
    weights=load_weights(PRIVATE/'head.npz')
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=Features(model,tok)
    rev=FixtureReviews()
    checked=0
    for item,row,name in zip(cases,rows,variants(),strict=True):
        require(item['case']==row['case'],'Order mismatch')
        _,anchor,issue=reviewed(rev,tok,item,prompt(item))
        service=DocumentScorer(engine,rev.authority,anchor,item['tool'],item['excerpt'],weights,verify)
        wire,_,matches=issue(name)
        require(matches==0,'New full name collides with retained text')
        actual,secondary=service.assess_both(wire)
        expected=json.dumps(row['report'],sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
        require(expected==actual,'Different service report')
        require(secondary==activation_report(item,row['score']),'Different activation-only report')
        # Single, operator-owned engine. Check the weights and checkpoint once after the loop.
        service._service.close()
        checked+=1
        if checked%32==0:
            print(checked,'matched via service',flush=True)
    digest=engine.verify_parameters()
    verify()
    require(digest==integrity['parameters'] and checked==160,'Incomplete service check')
    result=dict(checked=checked,identical_reports=checked,identical_threshold_reports=checked,
        distinct_names=len(set(variants())),
        fixture_approvals=True,parameters=digest,predictions_hash=integrity['predictions_hash'],
        sources={s:sha(HERE/s) for s in ('service_replay.py','recovery_service.py')})
    write(RESULTS/'service.json',result)
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    replay(p.parse_args().checkpoint)
