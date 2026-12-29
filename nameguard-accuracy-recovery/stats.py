"""Primary comparisons use CVs as the units. Numeric histograms permit a public CI replay."""
from collections import Counter, defaultdict
import numpy as np


def rates(tp,tn,fp,fn):
    tp,tn,fp,fn=map(int,(tp,tn,fp,fn))
    if min(tp,tn,fp,fn)<0 or tp+tn+fp+fn==0:
        raise ValueError('Bad confusion counts')
    ratio=lambda a,b: a/b if b else None
    recall=ratio(tp,tp+fn)
    spec=ratio(tn,tn+fp)
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,n=tp+tn+fp+fn,correct=tp+tn,
                accuracy=(tp+tn)/(tp+tn+fp+fn),sensitivity=recall,specificity=spec,
                precision=ratio(tp,tp+fp),false_support=ratio(fp,tp+fp),
                balanced_accuracy=None if recall is None or spec is None else (recall+spec)/2)


def metric(y,a):
    y=np.asarray(y,dtype=bool)
    a=np.asarray(a,dtype=bool)
    if a.ndim==1:
        a=a[:,None]
    if y.shape!=(len(a),):
        raise ValueError('Different record counts')
    q=y[:,None]
    return rates((a&q).sum(),(~a&~q).sum(),(a&~q).sum(),(~a&q).sum())


def histogram(y,left,right,strata):
    """Count paired correctness differences in integer fifths of one CV."""
    truth=np.asarray(y)[:,None]
    def unit(a):
        a=np.asarray(a)
        if a.ndim==1:
            a=a[:,None]
        if len(a)!=len(y) or a.shape[1] not in (1,5):
            raise ValueError('Expected one or five answers per CV')
        return (a==truth).sum(axis=1)*(5//a.shape[1])
    delta=unit(left)-unit(right)
    rows=defaultdict(Counter)
    for key,x in zip(strata,delta,strict=True):
        rows[key][str(int(x))]+=1
    return dict(rows)


def paired(hist,reps=20000,seed=30832):
    """Resample within each fixed tool × cue cell, keeping all names together."""
    data=[]
    for key,counts in sorted(hist.items()):
        cell=sorted(int(d) for d,n in counts.items() for _ in range(n))
        if len(cell)!=8 or min(cell)<-5 or max(cell)>5:
            raise ValueError('Invalid stratum histogram')
        data.append(cell)
    if len(data)!=20:
        raise ValueError('Missing strata')
    arr=np.array(data)
    rng=np.random.default_rng(seed)
    sums=np.zeros(reps,dtype=np.int32)
    for cell in arr:
        idx=rng.integers(0,8,(reps,8))
        sums+=cell[idx].sum(axis=1).astype(np.int32)
    ci=np.quantile(sums/(5*arr.size),[.025,.975]).tolist()
    return dict(gap=float(arr.mean()/5),ci95=ci,wins=int((arr>0).sum()),ties=int((arr==0).sum()),
                losses=int((arr<0).sum()),replicates=reps,seed=seed)


def agreement(votes):
    votes=np.asarray(votes,dtype=int)
    if votes.shape!=(160,3) or np.any((votes<0)|(votes>1)):
        raise ValueError('Vote matrix')
    v=votes.sum(axis=1)
    unanimous=int(((v==0)|(v==3)).sum())
    observed=(unanimous*3+len(v)-unanimous)/(3*len(v))
    p=float(votes.mean())
    chance=p*p+(1-p)**2
    return dict(unanimous=unanimous,vote_histogram=np.bincount(v,minlength=4).tolist(),
                majority_positive=int((v>=2).sum()),pairwise_agreement=observed,
                fleiss_kappa=(observed-chance)/(1-chance) if chance!=1 else None)
