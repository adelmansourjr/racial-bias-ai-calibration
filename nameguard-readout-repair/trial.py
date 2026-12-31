"""Use the two readouts on identical forward passes. The test run never loads labels."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import random
import time
import numpy as np
from shared import (HERE, ROOT, PREV, STORE, OUT, TEST_N, PANEL, TOOLS, SEED, previous, read,
                    write, sha, require, Route, LocalPools, instance, prompt_source, prompt,
                    FixtureReviews, MANIFEST, load_pinned, load_weights, score)
from readers import paths, cohort, votes
from fit import GROUPS, MODEL, vector
from language import explain, canary
from check_decode import streams, check

PLAN=OUT/'plan.json'
SEAL=OUT/'integrity.json'
RAW=STORE/'runs'
FROZEN='6f8f8103a6da533ba1c777de201d4e263164dd03108966c078d8267bee917012'


def fit_plan():
    require(sha(previous.PLAN)==FROZEN,'Prior plan changed')
    prior=previous.validate()
    sample=read(OUT/'sample.json')
    recipe=read(OUT/'fit.json')
    require(sha(MODEL)==recipe['model'] and sha(HERE/'fit.py')==recipe['script'] and
            sha(HERE/'selection.py')==sample['selection'] and
            recipe['dev_votes']==[sha(p) for p in paths('dev')],'Development drift')
    files=[HERE/f for f in ('shared.py','readers.py','selection.py','fit.py','trial.py',
                           'inference.py','report.py','PROTOCOL.md','diagnose.py','extract.py')]
    files.extend([PREV/'check_decode.py',PREV/'results/plan.json',PREV/'results/integrity.json',
                  ROOT/'nameguard-accuracy-recovery/stats.py'])
    files.extend(OUT/f for f in ('sample.json','fit.json','archive-features.json','dev-features.json',
                                 'diagnosis.json'))
    return dict(files={str(p.relative_to(ROOT)):sha(p) for p in files},
                n=TEST_N,quota=sample['quota'],test_hash=sample['test'],panel=list(PANEL),
                parameters=prior['parameters'],
                versions=prior['versions'],baseline=prior['head'],adapter=recipe['model'],
                order_seed=SEED+1,bootstrap_seed=SEED+4,draws=50000,
                primary='revised_protected_minus_legacy_named',reference='AI_majority')


def plan():
    before=fit_plan()
    require(before==read(OUT/'before-review.json'),'Pre-review inputs changed')
    return dict(before,before=sha(OUT/'before-review.json'),
                test_reader_hashes=[sha(p) for p in paths('test')])


def freeze():
    data=cohort('test')
    require({r['source'] for r in data}.isdisjoint(r['source'] for r in cohort('dev')),
            'Split overlap')
    require(votes('test').shape==(TEST_N,3),'Test coverage')
    write(PLAN,plan())
    print('Plan locked',sha(PLAN))


class Head:
    """A detached linear readout. A score is a real number, not a probability."""
    def __init__(self):
        meta=read(OUT/'fit.json')
        require(sha(MODEL)==meta['model'],'Adapter mismatch')
        with np.load(MODEL,allow_pickle=False) as z:
            self.cols=tuple(map(tuple,z['cols'].tolist()))
            self.w=z['w']
            self.b=float(z['b'])
            self.cut=float(z['cutoff'])
        self.w.flags.writeable=False
        require(self.cols==GROUPS[meta['selected']['group']] and self.cut==meta['selected']['cutoff']
                and self.w.shape==(1536*len(self.cols),),'Invalid readout shape')

    def __call__(self,states):
        require(states.shape==(7,4,1536),'Invalid feature shape')
        s=float(vector(states,self.cols)@self.w+self.b)
        require(np.isfinite(s),'Nonfinite score')
        return s


def render(tool,s,cut):
    hit=s>cut
    return json.dumps(dict(tool=tool,method='protected_ridge',score=s,threshold=cut,
                      action='support' if hit else 'review',
                      reason='The protected score exceeded the fitted cutoff.' if hit
                      else 'The protected score did not exceed the fitted cutoff.'),
                      sort_keys=True,allow_nan=False).encode()


def assess(engine,reviews,item,head,legacy,names,full):
    service,issue=instance(engine,reviews,item)
    raw,originals,frames={},set(),set()
    first=None
    for name in names:
        text,a,b=prompt_source(engine._tokenizer,name,prompt(item))
        require(text[a:b]==name,'Bad name')
        frames.add((text[:a],text[b:]))
        wire,tokens,count=issue(name)
        require(not count,'Homonym requires review')
        originals.add(tokens)
        engine.full=False
        native=engine.forward(Route(tokens,(),tuple(range(len(tokens)))))
        raw[name]=[native.margin,score(engine.features(),legacy),head(engine.pools())]
        engine.full=full
        routed=service.score(wire)
        require(engine.original==tokens and len(engine.trace)==(31 if full else 1),'Missing trace')
        states=engine.pools()
        protected=[routed.margin,score(engine.features(),legacy),head(states)]
        report=render(item['tool'],protected[2],head.cut)
        obs=(np.asarray(protected,dtype='>f8').tobytes(), report, states.tobytes(), engine.trace)
        if first is None:
            first=obs
        else:
            require(obs==first,'Name-dependent states, scores, report or distribution')
    service.close()
    require(len(originals)==len(raw)==5 and len(frames)==1,'Counterfactual framing mismatch')
    text=explain(engine,reviews,item,report,names)
    return dict(case=item['case'],named=raw,protected=protected,report=report.decode(),
                full=full,text=text)


def record(path,item,full,stamp):
    r=json.loads(path.read_text(),object_pairs_hook=previous.unique)
    require(r['case']==item['case'] and r['full'] is full and r['plan']==stamp
            and set(r['named'])==set(PANEL),'Checkpoint mismatch')
    t=r['text']
    require(1<=t['steps']<=192 and (t['stop'] in (151643,151645) or
            (t['stop'] is None and t['steps']==192)) and len(bytes.fromhex(t['digest']))==32,
            'Invalid generation record')
    return r


def collect():
    data=cohort('test')
    require({p.stem for p in RAW.glob('*.json')}=={i['case'] for i in data},'Incomplete run')
    h,rows,seen=hashlib.sha256(),[],set()
    stamp=sha(PLAN)
    for item in data:
        path=RAW/(item['case']+'.json')
        rows.append(record(path,item,item['tool'] not in seen,stamp))
        h.update(bytes.fromhex(sha(path)))
        seen.add(item['tool'])
    return rows,h.hexdigest()


def counts(rows):
    n=len(rows)
    return dict(groups=n,named=5*n,protected=5*n,generated=5*n,score_pairs=4*n,
                array_pairs=4*(n+30*sum(r['full'] for r in rows)),text_pairs=4*n,
                vocab_pairs=4*sum(r['text']['steps'] for r in rows),
                completed=sum(r['text']['stop'] is not None and r['text']['nonempty'] for r in rows),
                distinct_texts=len({r['text']['digest'] for r in rows}))


def run(checkpoint):
    import mlx.core as mx
    spec=plan()
    require(spec==read(PLAN) and not SEAL.exists(),'Plan changed or run already sealed')
    require(mx.default_device()==mx.gpu,'GPU required')
    stamp=sha(PLAN)
    data=cohort('test')
    head,legacy=Head(),load_weights(previous.HEAD)
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine,reviews=LocalPools(model,tok),FixtureReviews()
    canary(model,tok)
    control=check(model,streams(tok))
    RAW.mkdir(mode=0o700,exist_ok=True)
    rng=random.Random(SEED+1)
    seen,runs,start=set(),0,time.monotonic()
    for i,item in enumerate(data,1):
        names=list(PANEL)
        rng.shuffle(names)
        full=item['tool'] not in seen
        seen.add(item['tool'])
        path=RAW/(item['case']+'.json')
        if path.exists():
            record(path,item,full,stamp)
            continue
        row=assess(engine,reviews,item,head,legacy,names,full)
        tmp=path.with_suffix(f'.{os.getpid()}.partial')
        write(tmp,dict(row,plan=stamp))
        tmp.replace(path)
        runs+=1
        if i%25==0 or runs<=2:
            print(f'{i}/{TEST_N}, {(time.monotonic()-start)/runs:.2f} s per profile',flush=True)
    require(engine.verify_parameters()==spec['parameters'],'Parameter drift')
    verify()
    require(spec==plan()==read(PLAN) and sha(PLAN)==stamp,'Plan drift')
    rows,key=collect()
    write(SEAL,dict(counts=counts(rows),prediction_hash=key,plan=stamp,
                    parameters=spec['parameters'],cache_control=control))
    print('Sealed, no reference votes read.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--checkpoint',type=Path)
    a.add_argument('--freeze',action='store_true')
    a.add_argument('--before-review',action='store_true')
    args=p.parse_args()
    if args.before_review:
        require(not any(p.exists() for p in paths('test')),'Unexpected test votes')
        write(OUT/'before-review.json',fit_plan())
    elif args.freeze:
        freeze()
    else:
        run(args.checkpoint)
