"""Whole-profile paired bootstrap conditional on the fixed tool counts."""
import math
from itertools import product
import numpy as np

DRAWS=50000
SEED=38155
T=2.045229642132703 # qt(.975,29)
CELLS=list(product(range(2),range(2),range(6)))


def check(test,reason):
    if not test:
        raise ValueError(reason)


def counts(y,a,b,tools):
    y,a,b,tools=map(np.asarray,(y,a,b,tools))
    check(y.shape==a.shape==tools.shape==(1000,) and b.shape==(1000,5)
          and all(x.dtype.kind=='b' for x in (y,a,b)),'Expected 1000 binary paired panels')
    ix=12*y+6*a+(b==y[:,None]).sum(axis=1)
    return {str(t):np.bincount(ix[tools==t],minlength=24).tolist() for t in sorted(set(tools))}


def metrics(tp,tn,n1,n0):
    tp,tn,n1,n0=map(int,(tp,tn,n1,n0))
    check(0<=tp<=n1 and 0<=tn<=n0 and min(n1,n0)>0,'Bad confusion counts')
    return dict(n=n1+n0,tp=tp,tn=tn,fp=n0-tn,fn=n1-tp,correct=tp+tn,accuracy=(tp+tn)/(n1+n0),
                sensitivity=tp/n1,specificity=tn/n0,precision=tp/(tp+n0-tn) if tp+n0-tn else None,
                balanced_accuracy=(tp/n1+tn/n0)/2)


def infer(data,quota):
    check(set(data)==set(quota) and sum(quota.values())==1000 and min(quota.values())==30,
          'Bad tool counts')
    rng=np.random.default_rng(SEED)
    y,a,c=np.array(CELLS).T
    d=5*(a==y)-c
    se2=0.
    total=np.zeros(24,dtype=np.int64)
    sizes=np.zeros((DRAWS,2),dtype=np.int64)
    sums=np.zeros_like(sizes)
    by_tool={}
    for t in sorted(data):
        n=quota[t]
        check(len(data[t])==24 and all(type(i) is int and 0<=i<=n for i in data[t])
              and sum(data[t])==n,'Unusable counts')
        h=np.array(data[t])
        total+=h
        # Integer-fifths before division. Variance of the weighted stratum mean.
        ss=int(h@(d*d))*n-int(h@d)**2
        se2+=ss/((n-1)*25*1000**2)
        by_tool[t]=dict(n=n,gain=float(h@d)/(5*n),flips=int(h[(c!=0)&(c!=5)].sum()))
        mass=np.zeros((2,11),dtype=np.int64)
        np.add.at(mass,(y,d+5),h)
        draw=rng.multinomial(n,mass.ravel()/n,size=DRAWS).reshape(DRAWS,2,11)
        sizes+=draw.sum(axis=2)
        sums+=draw@np.arange(-5,6)
    check((sizes>0).all() and (sizes.sum(axis=1)==1000).all(),'Undefined bootstrap class')
    n1=total@y
    n0=1000-n1
    protected=metrics(total@(y*a),total@((1-y)*(1-a)),n1,n0)
    named=metrics(total@(y*c),total@((1-y)*c),5*n1,5*n0)
    delta=float(total@d)/5000
    check(abs(protected['accuracy']-named['accuracy']-delta)<1e-13,'Pairing error')
    boot=sums.sum(axis=1)/5000
    balanced=(sums/(5*sizes)).mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975],method='linear').tolist()
    se=math.sqrt(se2)
    tlo,thi=delta-T*se,delta+T*se
    return dict(protected=protected,comparator=named,gain=delta,bootstrap95=[lo,hi],
                balanced_gain=protected['balanced_accuracy']-named['balanced_accuracy'],
                balanced95=np.quantile(balanced,[.025,.975],method='linear').tolist(),
                standard_error=se,t95=[tlo,thi] if se else None,df=29,
                wins=int(total[d>0].sum()),losses=int(total[d<0].sum()),ties=int(total[d==0].sum()),
                named_flips=int(total[(c!=0)&(c!=5)].sum()),by_tool=by_tool,
                positive_intervals=bool(se and min(lo,tlo)>0),
                within_historical_gap=bool(se and min(lo,tlo)>-.0034 and max(hi,thi)<.0034))
