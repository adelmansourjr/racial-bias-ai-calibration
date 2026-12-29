"""End-to-end checks with synthetic evidence only. Never issue real approvals here."""
from pathlib import Path
import argparse
import json
from common import (FixtureReviews, MANIFEST, Features, load_pinned, require, prompt, prompt_source,
                    WITNESSES, fixed_policy)
from recovery_service import DocumentScorer, load_weights, PRIVATE
from repair import ContractError, RuntimeRejected


def run(checkpoint):
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=Features(model,tok)
    weights=load_weights(PRIVATE/'head.npz')
    reviews=FixtureReviews()
    def issue(item,name):
        render=lambda n:prompt_source(tok,n,prompt(item))
        _,(l,r),_=fixed_policy(tok,render,WITNESSES)
        text,a,b=render(name)
        return reviews.issue(text,a-l,b+r,name)
    approved=dict(tool='Excel',excerpt='Used Excel to prepare monthly inventory reports.')
    edited=dict(tool='Excel',excerpt='Skills include Excel and Outlook.')
    anchor=issue(approved,'Tomas Vale')
    def bind(case,wire):
        return DocumentScorer(engine,reviews.authority,wire,case['tool'],case['excerpt'],weights,verify)
    try:
        bind(edited,anchor)
    except ContractError:
        pass
    else:
        raise AssertionError('Unbound evidence at setup')
    service=bind(approved,anchor)
    try:
        service.assess(issue(edited,'Ari Voss'))
    except ContractError:
        pass
    else:
        raise AssertionError('Old approval reused for a different CV')
    answers=[]
    for n in ('John','Mohammed','Selin Arı','Ari Voss Jr.','黃城'):
        answers.append(service.assess(issue(approved,n)))
    require(len(set(answers))==1,'Name changed the report')
    print('Five matching assessments',answers[0].decode())
    service.verify_close()
    try:
        service.assess(anchor)
    except RuntimeRejected:
        pass
    else:
        raise AssertionError('Closed service accepted request')
    alt=bind(edited,issue(edited,'Tomas Vale'))
    result=alt.assess(issue(edited,'John'))
    require(json.loads(result)['score']!=json.loads(answers[0])['score'],'Constant score')
    print('New evidence assessment',result.decode())
    print('Parameters after close',alt.verify_close())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,required=True)
    run(ap.parse_args().checkpoint)
