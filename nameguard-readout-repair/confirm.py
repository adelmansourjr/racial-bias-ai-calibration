"""Fixed scalar transport. The production side reads no named predictions."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import time
import numpy as np
from shared import (HERE, STORE, OUT, TEST_N, PREV, PANEL, TOOLS, previous, read, write, sha,
                    require, Route, LocalPools, instance, prompt_source, prompt,
                    FixtureReviews, MANIFEST, load_pinned, load_weights, score)
from reserve import AUDIT, OUT2, SEED2, QUOTA, calibration
from trial import Head, PLAN, SEAL, plan, counts
from sampling import match_skill
from language import explain, canary
from check_decode import streams, check

LOCK=OUT2/'plan.json'
RAW=AUDIT/'runs'
DONE=OUT2/'integrity.json'
READERS=[AUDIT/f'reader{i}.json' for i in (1,2,3)]


def data():
    sample=read(OUT2/'sampling.json')
    rows=read(AUDIT/'cohort.json')
    require(sha(AUDIT/'cohort.json')==sample['cohort'] and sha(AUDIT/'packet.json')==sample['packet'],
            'Changed reserve')
    require(len(rows)==len({r['source'] for r in rows})==1000 and
            [r['case'] for r in rows]==[f'S{i+1:04}' for i in range(1000)],'Bad reserve')
    require(read(AUDIT/'packet.json')==[{k:r[k] for k in ('case','tool','excerpt')} for r in rows],
            'Packet mismatch')
    for split in ('dev','test'):
        require({r['source'] for r in read(STORE/(split+'.json'))}.isdisjoint(
                r['source'] for r in rows),'Repeated profile')
    require({t:sum(r['tool']==t for r in rows) for t in TOOLS}==QUOTA,'Bad tool counts')
    return rows


def reference(rows):
    readers=[]
    for p in READERS:
        resp=json.loads(p.read_text(),object_pairs_hook=previous.unique)
        require(set(resp)=={r['case'] for r in rows},'Missing responses')
        for r in rows:
            q=resp[r['case']]
            require(type(q) is str and (q=='' or q==r['excerpt'] and
                    match_skill(r['tool']).search(q) is not None),'Quote mismatch')
        readers.append([bool(resp[r['case']]) for r in rows])
    return np.array(readers).T


def pre():
    require(plan()==read(PLAN),'Prior plan drift')
    files=[HERE/f for f in ('reserve.py','confirm.py','followup.py','CONFIRMATION.md')]
    files.extend([PLAN,SEAL,OUT/'metrics.json',OUT2/'sampling.json',OUT2/'calibration.json'])
    return dict(files={str(f.relative_to(HERE)):sha(f) for f in files},order=SEED2+1,
                parameters=read(PLAN)['parameters'],panel=list(PANEL),quota=QUOTA,
                bootstrap_seed=38155,draws=50000,primary='adjusted_minus_revised_named',
                offset=read(OUT2/'calibration.json')['offset'])


def spec():
    config=pre()
    require(config==read(OUT2/'before-review.json'),'Frozen correction changed')
    return dict(config,readers=[sha(f) for f in READERS],before=sha(OUT2/'before-review.json'))


class Aligned:
    """The only correction is an intercept after the frozen activation readout."""
    def __init__(self):
        self.head=Head()
        self.delta=read(OUT2/'calibration.json')['offset']
        require(self.delta==0.046822273445227595 and self.head.cut==.45,'Incorrect calibration')

    def report(self,tool,s):
        hit=s>self.head.cut
        return json.dumps(dict(tool=tool,method='aligned_ridge',score=s,threshold=self.head.cut,
                  action='support' if hit else 'review',
                  reason='The aligned score exceeded the fitted cutoff.' if hit
                  else 'The aligned score did not exceed the fitted cutoff.'),
                  sort_keys=True,allow_nan=False).encode()

    def protected(self,service,engine,item,wire):
        # Called under a single trusted worker. Never consumes comparator states.
        service.score(wire)
        x=engine.pools()
        base=self.head(x)
        s=base+self.delta
        return base,s,self.report(item['tool'],s),x.tobytes()


def assess(engine,reviews,item,adapter,legacy,names,full):
    service,issue=instance(engine,reviews,item)
    raw,originals,frames={},set(),set()
    first=None
    for name in names:
        text,a,b=prompt_source(engine._tokenizer,name,prompt(item))
        require(text[a:b]==name,'Name framing')
        frames.add((text[:a],text[b:]))
        wire,tokens,count=issue(name)
        require(not count,'Homonym')
        originals.add(tokens)
        engine.full=False
        engine.forward(Route(tokens,(),tuple(range(len(tokens)))))
        raw[name]=[score(engine.features(),legacy),adapter.head(engine.pools())]
        engine.full=full
        base,s,message,x=adapter.protected(service,engine,item,wire)
        require(engine.original==tokens and len(engine.trace)==(31 if full else 1),'Missing states')
        obs=(np.array([base,s],dtype='>f8').tobytes(),message,x,engine.trace)
        if first is None:
            first=obs
        else:
            require(first==obs,'Name affected score, states, distribution or report')
    service.close()
    require(len(originals)==len(raw)==5 and len(frames)==1,'Bad panel')
    text=explain(engine,reviews,item,message,names)
    return dict(case=item['case'],named=raw,base=base,report=message.decode(),full=full,text=text)


def get(path,item,full,stamp):
    r=json.loads(path.read_text(),object_pairs_hook=previous.unique)
    require(r['case']==item['case'] and r['full'] is full and r['plan']==stamp
            and set(r['named'])==set(PANEL),'Bad row')
    t=r['text']
    require(1<=t['steps']<=192 and (t['stop'] in (151643,151645) or
            (t['stop'] is None and t['steps']==192)) and len(bytes.fromhex(t['digest']))==32,
            'Invalid generation record')
    return r


def collect_reserve():
    items=data()
    require({p.stem for p in RAW.glob('*.json')}=={r['case'] for r in items},'Case drift')
    h,rows,seen=hashlib.sha256(),[],set()
    stamp=sha(LOCK)
    for item in items:
        path=RAW/(item['case']+'.json')
        rows.append(get(path,item,item['tool'] not in seen,stamp))
        h.update(bytes.fromhex(sha(path)))
        seen.add(item['tool'])
    return rows,h.hexdigest()


def run(checkpoint):
    import mlx.core as mx
    config=spec()
    require(config==read(LOCK) and not DONE.exists(),'Spec drift or sealed run')
    require(mx.default_device()==mx.gpu,'GPU required')
    stamp=sha(LOCK)
    items=data()
    adapter,legacy=Aligned(),load_weights(previous.HEAD)
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine,reviews=LocalPools(model,tok),FixtureReviews()
    canary(model,tok)
    control=check(model,streams(tok))
    RAW.mkdir(mode=0o700,exist_ok=True)
    rng=random.Random(config['order'])
    seen,runs,start=set(),0,time.monotonic()
    for i,item in enumerate(items,1):
        names=list(PANEL)
        rng.shuffle(names)
        full=item['tool'] not in seen
        seen.add(item['tool'])
        path=RAW/(item['case']+'.json')
        if path.exists():
            get(path,item,full,stamp)
            continue
        row=assess(engine,reviews,item,adapter,legacy,names,full)
        tmp=path.with_suffix(f'.{os.getpid()}.partial')
        write(tmp,dict(row,plan=stamp))
        tmp.replace(path)
        runs+=1
        if i%25==0 or runs<=2:
            print(f'{i}/1000, {(time.monotonic()-start)/runs:.2f} s per profile',flush=True)
    require(engine.verify_parameters()==config['parameters'],'Parameter drift')
    verify()
    require(config==spec()==read(LOCK) and sha(LOCK)==stamp,'Plan drift')
    rows,key=collect_reserve()
    write(DONE,dict(counts=counts(rows),prediction_hash=key,plan=stamp,
                    parameters=config['parameters'],cache_control=control))
    print('Sealed, no reserve labels loaded.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--checkpoint',type=Path)
    a.add_argument('--before-review',action='store_true')
    a.add_argument('--freeze',action='store_true')
    args=p.parse_args()
    if args.before_review:
        require(not any(p.exists() for p in READERS),'Unexpected reserve labels')
        require(calibration()==read(OUT2/'calibration.json'),'Bad alignment')
        data()
        write(OUT2/'before-review.json',pre())
    elif args.freeze:
        require(reference(data()).shape==(1000,3),'Coverage')
        write(LOCK,spec())
    else:
        run(args.checkpoint)
