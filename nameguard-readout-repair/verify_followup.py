"""Compare public reserve summaries with their paired counts, protocol and correction."""
from verify_repair import BASE,OUT,sha,compare,verify
from inference import infer,check,SEED,DRAWS
import json
import math


def read(name):
    return json.loads((OUT/'reserve'/(name+'.json')).read_text())


def verify_followup():
    verify()
    plan=read('plan')
    reference=read('before-review')
    m=read('metrics')
    seal=read('integrity')
    info=read('calibration')
    check(len(plan['readers'])==3 and plan['before']==sha(OUT/'reserve/before-review.json')
          and reference=={k:v for k,v in plan.items() if k not in ('readers','before')},'Lock mismatch')
    check(m['plan']==seal['plan']==sha(OUT/'reserve/plan.json') and
          m['integrity']==sha(OUT/'reserve/integrity.json') and seal['parameters']==plan['parameters']
          and plan['bootstrap_seed']==SEED and plan['draws']==DRAWS,'Unlinked records')
    for f,digest in plan['files'].items():
        check(sha(BASE/f)==digest,'Drift in '+f)
    check(plan['offset']==m['offset']==info['offset'] and
          math.isclose(info['before_mse']-info['after_mse'],info['offset']**2),'Calibration')
    check(math.isclose(m['mse_before']-m['mse_after'],
          m['offset']*(m['offset']+2*m['mean_residual']),abs_tol=1e-14),'MSE identity')
    check(math.isclose(m['mse_reduction'],1-m['mse_after']/m['mse_before']),'Ratio drift')
    pairs=read('pairs')
    check(set(pairs)=={'primary','uncorrected','vs_legacy','vs_unadjusted'},'Missing control')
    for key,h in pairs.items():
        r=infer(h,plan['quota'])
        compare(r,m['comparisons'][key])
        a='unadjusted' if key=='uncorrected' else 'adjusted'
        b={'vs_legacy':'legacy_named','vs_unadjusted':'unadjusted'}.get(key,'revised_named')
        for method,actual in [('protected',a),('comparator',b)]:
            for item in ('n','tp','tn','fp','fn','correct'):
                factor=5 if actual=='unadjusted' and method=='comparator' else 1
                check(r[method][item]==m['methods'][actual][item]*factor,'Confusion mismatch')
    changes=m['comparisons']['vs_unadjusted']
    check(m['adjustment_changes']==changes['wins']+changes['losses'],'Bad change count')
    c=seal['counts']
    ctl=seal['cache_control']
    ok=(c['completed']==c['groups']==1000 and c['score_pairs']==c['text_pairs']==4000 and
        c['array_pairs']==5200 and c['generated']==c['protected']==c['named']==5000 and
        8000<=c['vocab_pairs']<=768000 and ctl['distinct_history_pairs']==58 and
        ctl['homogeneous_row_matches']==150 and ctl['permuted_row_matches']==30)
    r=m['comparisons']['primary']
    check(ok==m['conformance'] and m['superiority']==(ok and r['positive_intervals'])
          and m['point_target']==(ok and r['gain']>=0),'Claim mismatch')
    print('Reserve replay passed. Point target =',m['point_target'],'superiority =',m['superiority'])


if __name__=='__main__':
    verify_followup()
