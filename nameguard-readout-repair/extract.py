"""Collect protected features on development records only."""
import argparse
from pathlib import Path
import time
import numpy as np
from shared import (previous, old_data, STORE, OUT, PREV, sha, write, read, require, load_weights,
                    LocalPools, FixtureReviews, load_pinned, MANIFEST, instance, score, PANEL, DEV_N)


def extract(checkpoint, split):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'GPU required')
    plan = previous.validate()
    if split == 'archive':
        rows, _ = old_data()
        from run_large import collect
        prior, signature = collect()
        require(read(PREV/'results/integrity.json')['predictions']==signature,'Archive mismatch')
    else:
        path = STORE/'dev.json'
        require(sha(path)==read(OUT/'sample.json')['dev'],'Dev mismatch')
        rows = read(path)
        require(len(rows)==DEV_N,'Dev count')
    start=time.monotonic()
    model,tok,verify = load_pinned(checkpoint,MANIFEST)
    engine = LocalPools(model,tok)
    engine.full = False
    reviews = FixtureReviews()
    weights = load_weights(previous.HEAD)
    folder = STORE/split
    folder.mkdir(exist_ok=True)
    states = []
    for i,item in enumerate(rows):
        p = folder/(item['case']+'.npy')
        if not p.exists():
            service, issue = instance(engine,reviews,item)
            wire,tokens,matches = issue(PANEL[i%5])
            service.score(wire)
            require(engine.original==tokens and matches==0,'Input mismatch')
            service.close()
            tmp = p.with_suffix('.part')
            with tmp.open('wb') as f:
                np.save(f,engine.pools(),allow_pickle=False)
            tmp.replace(p)
        x = np.load(p,allow_pickle=False)
        require(x.shape==(7,4,1536) and x.dtype==np.float32 and np.isfinite(x).all(),'Invalid matrix')
        if split=='archive':
            require(score(x[:,:2],weights)==__import__('json').loads(prior[i]['report'])['score'],
                    'Archived readout mismatch')
        states.append(x)
        if (i+1)%50==0 or i==0: print(split,i+1,round(time.monotonic()-start,1),flush=True)
    require(engine.verify_parameters()==plan['parameters'],'Parameter drift')
    verify()
    out=STORE/(split+'.npy')
    with out.open('xb') as f:
        np.save(f,np.stack(states),allow_pickle=False)
    write(OUT/(split+'-features.json'),dict(n=len(rows),hash=sha(out),parameters=plan['parameters'],
          sources={f:sha(Path(__file__).parent/f) for f in ['extract.py','shared.py']}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('split',choices=['archive','dev'])
    args=p.parse_args()
    extract(args.checkpoint,args.split)
