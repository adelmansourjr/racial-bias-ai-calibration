"""Ridge on pooled frozen states. No test records or test votes enter this module."""
from pathlib import Path
import numpy as np
from shared import (HERE, STORE, OUT, SEED, DEV_N, TOOLS, previous, old_data, read, write, sha,
                    require, digest, load_weights)
from readers import cohort, paths, votes
from stats import metric

# Each feature block uses a fixed set of transformer layers.
# 0 final token, 1 whole sequence, 2 evidence only, 3 target neighbourhood.
BASE = ((1,1),(4,1))
LAST = ((2,0),(4,0),(6,0))
LOCAL = ((1,3),(3,3),(4,3),(5,3))
TEXT = ((1,2),(3,2),(5,2))
GROUPS = {'original':BASE, 'local':LOCAL, 'excerpt':TEXT,
          'local_last':LOCAL+LAST, 'excerpt_last':TEXT+LAST,
          'local_excerpt':LOCAL+TEXT, 'all':LOCAL+LAST+TEXT+BASE}
PENALTY = (.03,.15,.75,3.)
CUTS = np.arange(34,61,dtype=float)/100
FOLDS = 5
MODEL=STORE/'adapter.npz'


def vector(x,cols):
    a=np.stack([x[...,i,j,:] for i,j in cols],axis=-2).astype(np.float64)
    scale=np.linalg.norm(a,axis=-1,keepdims=True)
    require((scale>0).all() and np.isfinite(scale).all(),'Bad vector')
    return (a/scale).reshape(*x.shape[:-3],-1)


def ridge(x,y,penalty):
    centre=x.mean(axis=0)
    residual=x-centre
    gram=residual@residual.T
    amount=penalty*np.trace(gram)/len(y)
    require(amount>0,'No variation')
    gram.flat[::len(y)+1]+=amount
    w=residual.T@np.linalg.solve(gram,y-y.mean())
    return w,float(y.mean()-centre@w)


def split_ids(rows):
    folds=np.zeros(len(rows),dtype=int)
    for tool in TOOLS:
        idx=[i for i,r in enumerate(rows) if r['tool']==tool]
        order=sorted(idx,key=lambda i:digest(f'fold:{SEED}:{rows[i]["case"]}'))
        folds[order]=np.arange(len(order))%FOLDS
    return folds


def cross_predictions(x,y,folds):
    # Cache inner products. Center using the training fold only.
    k=x@x.T
    scores=np.empty((len(PENALTY),len(y)))
    for i in range(FOLDS):
        val=folds==i
        train=~val
        a=k[np.ix_(train,train)]
        b=k[np.ix_(val,train)]
        avg=a.mean(axis=0)
        gram=a-avg-avg[:,None]+avg.mean()
        held=b-avg-b.mean(axis=1,keepdims=True)+avg.mean()
        v=y[train]
        strength=np.trace(gram)/len(v)
        for j,pen in enumerate(PENALTY):
            mat=gram.copy()
            mat.flat[::len(v)+1]+=pen*strength
            scores[j,val]=held@np.linalg.solve(mat,v-v.mean())+v.mean()
    require(np.isfinite(scores).all(),'Invalid predictions')
    return scores


def features(split):
    path=STORE/(split+'.npy')
    info=read(OUT/(split+'-features.json'))
    require(info['hash']==sha(path) and all(sha(HERE/f)==h for f,h in info['sources'].items()),
            'Feature extraction drift')
    x=np.load(path,allow_pickle=False)
    require(x.shape==(info['n'],7,4,1536),'Wrong feature matrix')
    return x


def fit():
    rows,labels=old_data()
    readers=votes('dev')
    d=cohort('dev')
    y=np.concatenate([labels, readers.sum(axis=1)>=2])
    folds=np.concatenate([split_ids(rows), split_ids(d)])
    x=np.concatenate([features('archive'),features('dev')])
    require(len(x)==len(y)==1825,'Sample mismatch')
    w,b=load_weights(previous.HEAD)
    old=vector(x,BASE)@w+b
    groups={'archive':np.arange(len(y))<len(rows),'dev':np.arange(len(y))>=len(rows)}
    def both(a):
        return {name:metric(y[m],a[m]) for name,m in groups.items()}
    best=None
    table={}
    for key,cols in GROUPS.items():
        scores=cross_predictions(vector(x,cols),y,folds)
        candidates=[]
        for j,pen in enumerate(PENALTY):
            s=scores[j]
            for cut in CUTS:
                a=s>cut
                m=metric(y,a)
                # Prioritize agreement. Give balanced agreement one quarter of the weight.
                obj=.75*m['accuracy']+.25*m['balanced_accuracy']
                order=(obj,m['accuracy'],-abs(cut-.5),pen,-len(cols))
                candidates.append((order,dict(group=key,cutoff=float(cut),penalty=pen,
                                              objective=obj,oof=both(a))))
        winner=max(candidates,key=lambda pair:pair[0])
        if best is None or best[0]<winner[0]:
            best=winner
        table[key]=winner[1]
        print(key,winner[1]['penalty'],winner[1]['cutoff'],
              [r['correct'] for r in winner[1]['oof'].values()],flush=True)
    selected=best[1]
    cols=GROUPS[selected['group']]
    w,b=ridge(vector(x,cols),y,selected['penalty'])
    with MODEL.open('xb') as f:
        np.savez(f,w=w,b=b,cols=np.asarray(cols),cutoff=selected['cutoff'])
    write(OUT/'fit.json',dict(model=sha(MODEL),script=sha(Path(__file__)),folds=FOLDS,selected=selected,
          table=table,baseline=both(old>.5),dev_votes=[sha(p) for p in paths('dev')],
          reader_counts=np.bincount(readers.sum(axis=1),minlength=4).tolist(),penalties=PENALTY,
          archive=sha(OUT/'archive-features.json'),dev=sha(OUT/'dev-features.json')))


if __name__=='__main__':
    fit()
