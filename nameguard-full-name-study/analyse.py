"""Join the locked references and predictions only after inference is sealed."""
from collections import Counter
import json
import math
import numpy as np
from lock import (N, DRAWS, SEED, OUT, PANEL, TOOLS, PLAN, sha, read, write,
                  require, validate, cohort, votes, unique)
from run_large import collect, counts, SEAL
from recovery_service import activation_report
from stats import metric as measure
import paired

TABLE = OUT / 'paired.csv'
METRICS = OUT / 'metrics.json'


def describe(y, a, b):
    sa, sb = measure(y,a), measure(y,b)
    return dict(n=len(y), positive=int(y.sum()), protected=sa, native=sb,
                gain=sa['accuracy']-sb['accuracy'], native_flips=int((b != b[:,:1]).any(axis=1).sum()))


def agreement(reader, a, b):
    n = len(reader)
    nv = reader.sum(axis=1)
    disputed = (nv > 0) & (nv < 3)
    y = nv >= 2
    p = float(reader.mean())
    observed = 1 - (2/3)*float(disputed.mean())
    expected = p*p + (1-p)**2
    # Reversing one binary reference changes the sign of its paired difference.
    d = 5*(a == y) - (b == y[:,None]).sum(axis=1)
    centre = int(d[~disputed].sum())
    width = int(np.abs(d[disputed]).sum())
    return dict(vote_histogram=np.bincount(nv,minlength=4).tolist(),
                unanimous=int((~disputed).sum()), fleiss_kappa=(observed-expected)/(1-expected),
                reader_comparisons=[describe(r,a,b) for r in reader.T],
                disputed_gain_range=[(centre-width)/(5*n),(centre+width)/(5*n)],
                unanimous_only=describe(y[~disputed],a[~disputed],b[~disputed]))


def score_stats(values):
    ranges = np.ptp(values,axis=1)
    return dict(score_changes=int((ranges != 0).sum()), mean_span=float(ranges.mean()),
                max_span=float(ranges.max()), median_span=float(np.median(ranges)))


def evaluate():
    seal = read(SEAL)
    plan = validate()
    require(seal['plan'] == sha(PLAN) and seal['verified_parameters'] == plan['parameters']
            and seal['batch_control'] is True, 'Invalid seal')
    require((N, DRAWS, SEED) == (paired.SIZE, paired.DRAWS, paired.SEED), 'Analysis drift')
    rows, digest = collect()
    require(seal['predictions'] == digest and seal['counts'] == counts(rows), 'Output archive drift')
    items = cohort()
    annotations = np.array(votes(items),dtype=bool)
    require(annotations.shape == (N,3), 'Reader count drift')
    y = annotations.sum(axis=1) >= 2
    scores = []
    for i, r in zip(items,rows,strict=True):
        require(i['case'] == r['case'], 'Misaligned data')
        m = json.loads(r['report'], object_pairs_hook=unique)
        s = m['score']
        require(type(s) is float and math.isfinite(s)
                and r['report'].encode() == activation_report(i,s), 'Report mismatch')
        scores.append(s)
        text = r['text']
        require(type(text['nonempty']) is bool and text['stop'] in (151643,151645,None)
                and type(text['steps']) is int and len(bytes.fromhex(text['digest'])) == 32,
                'Invalid text summary')
    named = np.asarray([[r['raw'][name] for name in PANEL] for r in rows])
    logits = np.asarray([r['ab'] for r in rows])
    require(named.shape == (N,5,2) and logits.shape == (N,2)
            and np.isfinite(named).all() and np.isfinite(logits).all(), 'Invalid named predictions')
    a = np.array(scores) > .5
    b = named[:,:,0] > 0
    named_head = named[:,:,1] > .5
    routed_ab = logits[:,0] > logits[:,1]
    h = paired.histogram(y,a,b)
    result = paired.infer(h)
    for name, pred in [('protected',a),('native',b)]:
        independent = measure(y,pred)
        require(all(independent[k] == v for k,v in result[name].items()), 'Metric mismatch')
    require(result['native_flips'] == int((b != b[:,:1]).any(axis=1).sum()), 'Replay mismatch')
    compliant = paired.conform(seal['counts'])
    reference = agreement(annotations,a,b)
    def subgroup(mask):
        return describe(y[mask],a[mask],b[mask])
    tools = np.array([item['tool'] for item in items])
    near = np.array([item['near'] for item in items])
    control = dict(named_head=measure(y,named_head), protected_ab=measure(y,routed_ab),
                   named_head_flips=int((named_head != named_head[:,:1]).any(axis=1).sum()),
                   named_head_scores=score_stats(named[:,:,1]), native_scores=score_stats(named[:,:,0]),
                   protected_unique_scores=len(set(scores)),
                   named_head_vs_protected_disagreements=int((named_head != a[:,None]).sum()),
                   protected_ab_vs_protected_head_disagreements=int((routed_ab != a).sum()))
    output = dict(primary=result, reference=reference, controls=control, conformance=compliant,
                  joint_success=bool(compliant and result['statistical_criterion']),
                  by_tool={t:subgroup(tools==t) for t in TOOLS},
                  without_tool={t:subgroup(tools!=t) for t in TOOLS},
                  by_cue=dict(near=subgroup(near), other=subgroup(~near)),
                  native_by_name={name:measure(y,b[:,j]) for j,name in enumerate(PANEL)},
                  named_head_by_name={name:measure(y,named_head[:,j]) for j,name in enumerate(PANEL)},
                  completion=dict(stop_counts=dict(Counter(str(r['text']['stop']) for r in rows)),
                                  nonempty=sum(r['text']['nonempty'] for r in rows),
                                  distinct_explanations=len({r['text']['digest'] for r in rows})),
                  plan=sha(PLAN), seal=sha(SEAL))
    return h, output


if __name__ == '__main__':
    h, metrics = evaluate()
    if METRICS.exists():
        require(read(METRICS) == metrics and np.array_equal(paired.load(TABLE),h), 'Replay drift')
    else:
        paired.export(TABLE,h)
        write(METRICS,metrics)
    print(json.dumps({key:metrics[key] for key in ('primary','controls','conformance',
                                                  'joint_success','completion')},indent=2))
