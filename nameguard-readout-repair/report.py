"""Open only the completed, sealed test and compute the fixed comparisons."""
import json
import numpy as np
from trial import (PLAN, SEAL, OUT, PANEL, TOOLS, Head, read, write, sha, require, collect, counts,
                   plan, cohort, votes, render)
import inference as stats
from stats import metric


def readers(v,a,b):
    nv=v.sum(axis=1)
    y=nv>=2
    disputed=(nv>0)&(nv<3)
    p=float(v.mean())
    d=5*(a==y)-(b==y[:,None]).sum(axis=1)
    centre=int(d[~disputed].sum())
    width=int(np.abs(d[disputed]).sum())
    return dict(vote_hist=np.bincount(nv,minlength=4).tolist(),disputed=int(disputed.sum()),
          fleiss_kappa=1-float(disputed.mean())/(3*p*(1-p)),
          adverse_range=[(centre-width)/5000,(centre+width)/5000],
          per_reader_gains=[float((a==r).mean()-(b==r[:,None]).mean()) for r in v.T])


def evaluate():
    seal=read(SEAL)
    spec=plan()
    require(spec==read(PLAN) and seal['plan']==sha(PLAN) and seal['parameters']==spec['parameters']
            and (spec['bootstrap_seed'],spec['draws'])==(stats.SEED,stats.DRAWS),'Invalid plan')
    rows,sig=collect()
    require(sig==seal['prediction_hash'] and counts(rows)==seal['counts'],'Prediction archive drift')
    head=Head()
    docs=cohort('test')
    for r,doc in zip(rows,docs,strict=True):
        require(r['case']==doc['case'] and r['report'].encode()==render(doc['tool'],r['protected'][2],
                 head.cut),'Report reproduction failed')
    named=np.array([[r['named'][n] for n in PANEL] for r in rows])
    prot=np.array([r['protected'] for r in rows])
    require(named.shape==(1000,5,3) and prot.shape==(1000,3) and
            np.isfinite(named).all() and np.isfinite(prot).all(),'Score shape')
    v=votes('test')
    y=v.sum(axis=1)>=2
    tools=np.array([r['tool'] for r in docs])
    shift=read(OUT/'diagnosis.json')['mean_shift']
    models=dict(native=named[:,:,0]>0,protected_ab=prot[:,0]>0,legacy_named=named[:,:,1]>.5,
                legacy_protected=prot[:,1]>.5,offset_only=prot[:,1]>.5+shift,
                revised_named=named[:,:,2]>head.cut,revised_protected=prot[:,2]>head.cut,
                review_all=np.zeros_like(y))
    results={k:metric(y,p) for k,p in models.items()}
    by_name={k:{name:metric(y,models[k][:,i]) for i,name in enumerate(PANEL)}
             for k in ('legacy_named','revised_named','native')}
    scores={}
    for i,k in enumerate(('native','legacy_named','revised_named')):
        diff=prot[:,None,i]-named[:,:,i]
        scores[k]=dict(changes=int((np.ptp(named[:,:,i],axis=1)>0).sum()),
                       decision_changes=int((np.ptp(models[k].astype(int),axis=1)>0).sum()),
                       protected_distinct=len(set(prot[:,i])),
                       shift=float(diff.mean()),mean_abs_difference=float(np.abs(diff).mean()))
    a,b=models['revised_protected'],models['legacy_named']
    h={k:stats.counts(a1,b1,c1,tools) for k,a1,b1,c1 in [
          ('primary',y,a,b),('same_head',y,a,models['revised_named']),
          ('legacy',y,models['legacy_protected'],b),
          ('vs_old_protected',y,a,np.repeat(models['legacy_protected'][:,None],5,axis=1))]}
    comparisons={k:stats.infer(table,spec['quota']) for k,table in h.items()}
    for k,m in [('primary','legacy_named'),('same_head','revised_named'),('legacy','legacy_named')]:
        r=comparisons[k]
        key='legacy_protected' if k=='legacy' else 'revised_protected'
        require(all(results[key][f]==n for f,n in r['protected'].items()) and
                all(results[m][f]==n for f,n in r['comparator'].items()) and
                scores[m]['decision_changes']==r['named_flips'],'Marginal inconsistency')
    c=seal['counts']
    cache=seal['cache_control']
    ok=(c['completed']==c['groups']==1000 and c['score_pairs']==c['text_pairs']==4000 and
        c['array_pairs']==5200 and c['generated']==c['protected']==c['named']==5000 and
        8000<=c['vocab_pairs']<=768000 and cache['distinct_history_pairs']==58 and
        cache['homogeneous_row_matches']==150 and cache['permuted_row_matches']==30)
    gains={}
    for key in ('legacy_named','revised_named'):
        d=5*(a==y)-(models[key]==y[:,None]).sum(axis=1)
        gains[key]=dict(excel=float(d[tools=='Excel'].mean()/5),
                        other=float(d[tools!='Excel'].mean()/5))
    return h,dict(plan=sha(PLAN),integrity=sha(SEAL),methods=results,comparisons=comparisons,
                  readers=readers(v,a,b),scores=scores,by_name=by_name,excel=gains,
                  conformance=ok,joint_success=ok and comparisons['primary']['positive_intervals'])


if __name__=='__main__':
    h,metrics=evaluate()
    for target,obj in [('pairs.json',h),('metrics.json',metrics)]:
        path=OUT/target
        if path.exists():
            require(obj==read(path),'Analysis drift')
        else:
            write(path,obj)
    print(json.dumps({k:metrics[k] for k in ['methods','readers','scores','excel','joint_success']},
                     indent=2))
    for k,d in metrics['comparisons'].items():
        print(k,{f:d[f] for f in ['gain','bootstrap95','t95','balanced_gain','balanced95',
                                  'wins','ties','losses','within_historical_gap']})
