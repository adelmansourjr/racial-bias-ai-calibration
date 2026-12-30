"""Public statistical replay. Each unit is a CV with five repeated names."""
import csv
import itertools
import math
import numpy as np

SIZE = 825
DRAWS = 50000
SEED = 810228
T975 = 1.9628471160446774  # R, qt(.975,824)
CELLS = list(itertools.product(range(2), range(2), range(6)))
COLUMNS = ('label', 'protected', 'native_correct', 'count')


def check(value, reason):
    if not value:
        raise ValueError(reason)


def summary(tp, tn, fp, fn):
    tp, tn, fp, fn = map(int, (tp, tn, fp, fn))
    n = tp + tn + fp + fn
    check(n and min(tp, tn, fp, fn) >= 0, 'Invalid confusion matrix')
    recall = tp/(tp+fn) if tp+fn else None
    spec = tn/(tn+fp) if tn+fp else None
    return dict(n=n, correct=tp+tn, tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=(tp+tn)/n, sensitivity=recall, specificity=spec,
                precision=tp/(tp+fp) if tp+fp else None,
                balanced_accuracy=None if None in (recall, spec) else (recall+spec)/2)


def histogram(y, protected, native):
    y, protected, native = map(np.asarray, (y,protected,native))
    check(y.shape == protected.shape == (SIZE,) and native.shape == (SIZE,5)
          and all(a.dtype.kind == 'b' for a in (y, protected, native)), 'Expected binary CV panel')
    correct = (native == y[:,None]).sum(axis=1)
    return np.bincount(12*y + 6*protected + correct, minlength=24)


def export(path, h):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(COLUMNS)
        for cells, count in zip(CELLS, h, strict=True):
            writer.writerow((*cells,int(count)))


def load(path):
    with path.open(encoding='utf-8', newline='') as stream:
        data = list(csv.reader(stream))
    check(tuple(data[0]) == COLUMNS and len(data) == 25, 'Bad aggregate layout')
    rows = [tuple(int(x) for x in r) for r in data[1:]]
    check([r[:-1] for r in rows] == CELLS, 'Missing or misordered cells')
    return np.array([r[-1] for r in rows], dtype=np.int64)


def infer(h):
    h = np.asarray(h)
    check(h.shape == (24,) and h.dtype.kind in 'iu' and all(0 <= int(i) <= SIZE for i in h)
          and int(h.sum()) == SIZE, 'Bad counts')
    h = h.astype(np.int64)
    y, pred, correct = np.array(CELLS).T
    n1 = int(h @ y)
    n0 = SIZE - n1
    check(n1 and n0, 'Missing reference class')
    tp, tn = int(h @ (pred*y)), int(h @ ((1-pred)*(1-y)))
    btp, btn = int(h @ (correct*y)), int(h @ (correct*(1-y)))
    a = summary(tp,tn,n0-tn,n1-tp)
    b = summary(btp,btn,5*n0-btn,5*n1-btp)
    d = 5*(pred == y) - correct
    gain = float(h @ d)/(5*SIZE)
    check(abs(a['accuracy'] - b['accuracy'] - gain) < 1e-12, 'Incoherent gain')
    ss = int(h @ (d*d))*SIZE - int(h @ d)**2
    se = math.sqrt(ss / (25*SIZE**2*(SIZE-1)))
    # Bootstrap entire CVs. Cells that yield the same (label, difference)
    # are merged. This preserves the within-CV paired dependence exactly.
    mass = np.zeros((2,11), dtype=np.int64)
    np.add.at(mass, (y,d+5), h)
    boot = np.random.default_rng(SEED).multinomial(SIZE, mass.ravel()/SIZE,
                                                   size=DRAWS).reshape(DRAWS,2,11)
    denom = boot.sum(axis=2)
    check(bool(np.all(denom > 0)), 'A bootstrap draw lacks one class')
    sums = boot @ np.arange(-5,6)
    def ci(array):
        return np.quantile(array,[.025,.975],method='linear').tolist()
    bounds = ci(sums.sum(axis=1)/(5*SIZE))
    by_class = sums/(5*denom)
    t_ci = [gain-T975*se, gain+T975*se] if se else None
    return dict(n=SIZE, positive=n1, negative=n0, protected=a, native=b,
                review_all=summary(0,n0,0,n1),
                wins=int(h[d>0].sum()), ties=int(h[d==0].sum()), losses=int(h[d<0].sum()),
                native_flips=int(h[(correct!=0)&(correct!=5)].sum()),
                gain=gain, bootstrap_ci=bounds, standard_error=se, paired_t_ci=t_ci,
                t_statistic=gain/se if se else None, df=SIZE-1,
                balanced_gain=a['balanced_accuracy']-b['balanced_accuracy'],
                balanced_ci=ci(by_class.mean(axis=1)),
                sensitivity_ci=ci(by_class[:,1]), specificity_ci=ci(by_class[:,0]),
                statistical_criterion=bool(se and bounds[0] > 0 and t_ci[0] > 0))


def conform(counts):
    return (counts.get('cases') == SIZE and
            all(counts.get(k) == 5*SIZE for k in ('native','protected','generated')) and
            all(counts.get(k) == 4*SIZE for k in ('score_and_report_pairs','generated_pairs')) and
            counts.get('trace_arrays') == 4*(SIZE + 10*30) and
            counts.get('completed_groups') == SIZE and
            8*SIZE <= counts.get('vocabulary_pairs',0) <= 4*SIZE*192 and
            counts['vocabulary_pairs'] % 4 == 0)
