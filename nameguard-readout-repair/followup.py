"""Verification and public histograms for the independent transport test."""
import numpy as np
import json
from confirm import (DONE,LOCK,OUT2,Aligned,counts,reference,collect_reserve,data,read,write,
                     spec,sha,require,PANEL,QUOTA,TOOLS)
from report import readers
from stats import metric
import inference as stats


def evaluate():
    seal=read(DONE)
    frozen=spec()
    require(frozen==read(LOCK) and seal['plan']==sha(LOCK) and seal['parameters']==frozen['parameters']
            and stats.SEED==frozen['bootstrap_seed'] and stats.DRAWS==frozen['draws'],'Lock drift')
    rows,digest=collect_reserve()
    require(seal['prediction_hash']==digest and seal['counts']==counts(rows),'Output drift')
    adapter=Aligned()
    docs=data()
    tools=np.array([x['tool'] for x in docs])
    for d,r in zip(docs,rows,strict=True):
        require(r['case']==d['case'] and adapter.report(d['tool'],r['base']+adapter.delta)==
                r['report'].encode(),'Inconsistent output')
    named=np.array([[r['named'][n] for n in PANEL] for r in rows])
    s=np.array([r['base'] for r in rows])
    require(named.shape==(1000,5,2) and s.shape==(1000,) and
            np.isfinite(named).all() and np.isfinite(s).all(),'Invalid scores')
    v=reference(docs)
    y=v.sum(axis=1)>=2
    names=named[:,:,1]
    b=names>.45
    a=s+adapter.delta>.45
    old=named[:,:,0]>.5
    base=s>.45
    methods=dict(adjusted=a,revised_named=b,legacy_named=old,unadjusted=base)
    results={k:metric(y,p) for k,p in methods.items()}
    pairings={'primary':(a,b),'uncorrected':(base,b),'vs_legacy':(a,old),
              'vs_unadjusted':(a,np.repeat(base[:,None],5,axis=1))}
    hist={k:stats.counts(y,l,r,tools) for k,(l,r) in pairings.items()}
    comparisons={k:stats.infer(h,QUOTA) for k,h in hist.items()}
    for k,(l,r) in pairings.items():
        for method,arr in [('protected',l),('comparator',r)]:
            m=metric(y,arr)
            require(all(m[x]==z for x,z in comparisons[k][method].items()),'Marginal drift')
    err=names.mean(axis=1)-s
    c=seal['counts']
    cache=seal['cache_control']
    ok=(c['completed']==c['groups']==1000 and c['score_pairs']==c['text_pairs']==4000 and
        c['array_pairs']==5200 and c['generated']==c['protected']==c['named']==5000 and
        8000<=c['vocab_pairs']<=768000 and cache['distinct_history_pairs']==58 and
        cache['homogeneous_row_matches']==150 and cache['permuted_row_matches']==30)
    mse1=float(np.mean(err**2))
    mse2=float(np.mean((err-adapter.delta)**2))
    return hist,dict(plan=sha(LOCK),integrity=sha(DONE),methods=results,comparisons=comparisons,
        readers=readers(v,a,b),by_name={n:metric(y,b[:,j]) for j,n in enumerate(PANEL)},
        offset=adapter.delta,mean_residual=float((err-adapter.delta).mean()),
        mse_before=mse1,mse_after=mse2,mse_reduction=1-mse2/mse1,
        revised_named_score_changes=int((np.ptp(names,axis=1)>0).sum()),
        protected_distinct=len(set(s+adapter.delta)),adjustment_changes=int((base!=a).sum()),
        conformance=ok,point_target=ok and comparisons['primary']['gain']>=0,
        superiority=ok and comparisons['primary']['positive_intervals'])


if __name__=='__main__':
    hist,out=evaluate()
    for file,obj in [('metrics.json',out),('pairs.json',hist)]:
        path=OUT2/file
        if path.exists():
            require(read(path)==obj,'Analysis drift')
        else:
            write(path,obj)
    print(json.dumps({k:v for k,v in out.items() if k not in ('by_name','comparisons')},indent=2))
    for key,r in out['comparisons'].items():
        print(key,{k:r[k] for k in ('gain','bootstrap95','t95','balanced_gain','balanced95',
                                     'named_flips','wins','ties','losses','within_historical_gap')})
