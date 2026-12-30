"""Integer-arithmetic cross-check of the empirical CV bootstrap, without random draws."""
from pathlib import Path
from paired import SIZE, CELLS, load, check


def power(coeff, n):
    """Coefficients of F**n via F G' = n F' G. F must have a nonzero constant."""
    check(n > 0 and coeff and coeff[0] > 0 and all(type(a) is int and a >= 0 for a in coeff),
          'Expected nonnegative integer counts with a positive constant')
    out = [coeff[0] ** n]
    terms = [(i,x) for i,x in enumerate(coeff) if i and x]
    for k in range(1,n*(len(coeff)-1)+1):
        value = sum(((n+1)*i-k)*x*out[k-i] for i,x in terms if i <= k)
        q,r = divmod(value, k*coeff[0])
        check(r == 0 and q >= 0,'Invalid count recurrence')
        out.append(q)
    check(sum(out) == sum(coeff)**n,'Mass loss')
    return out


def exact(h):
    check(sum(map(int,h)) == SIZE and min(h) >= 0, 'Bad histogram')
    freq = [0]*11
    for (label, score, native), count in zip(CELLS,h,strict=True):
        freq[5+5*(label == score)-native] += int(count)
    lo = next(i for i,c in enumerate(freq) if c)
    hi = max(i for i,c in enumerate(freq) if c)
    counts = power(freq[lo:hi+1],SIZE)
    total = SIZE**SIZE
    offset = (lo-5)*SIZE
    check(sum((k+offset)*m for k,m in enumerate(counts)) ==
          total * sum((i-5)*x for i,x in enumerate(freq)), 'Incorrect bootstrap mean')
    def percentile(numerator):
        mass = 0
        for k,m in enumerate(counts):
            mass += m
            if 40*mass >= numerator*total:
                return k+offset
        raise ArithmeticError('Missing quantile')
    return [percentile(1),percentile(39)]


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent / 'results'
    for file in ('paired','named_head'):
        cut = exact(load(folder / (file+'.csv')))
        print(file, cut, 'denominator', 5*SIZE, 'percentile endpoints in points',
              [100*k/(5*SIZE) for k in cut])
