"""Deterministically integrate the stratified empirical bootstrap law.

An independent arithmetic check of the random bootstrap, not an exact coverage
guarantee for future samples. Each exponent is a difference in integer fifths.
"""
from collections import defaultdict
from common import RESULTS, read, require, write


def distribution(cells):
    law={0:1}
    total=1
    for hist in cells:
        n=sum(hist.values())
        if not n or any(type(v) is not int or v<=0 for v in hist.values()):
            raise ValueError('Positive integer multiplicities required')
        for _ in range(n):
            updated=defaultdict(int)
            for k,a in law.items():
                for value,b in hist.items():
                    updated[k+int(value)]+=a*b
            law=updated
        total*=n**n
    require(total==sum(law.values()),'Incorrect total count')
    return dict(law)


def integrate(hist):
    require(len(hist)==20 and all(sum(c.values())==8 for c in hist.values()),'Unexpected stratum sizes')
    law=distribution(hist.values())
    total=8**160
    def quantile(k):
        cum=0
        for delta,count in sorted(law.items()):
            cum+=count
            if cum*40>=total*k:
                return delta/800
        raise ArithmeticError('Bad quantile')
    return dict(ci95=[quantile(1),quantile(39)],
                mean=sum(d*c for d,c in law.items())/(total*800))


def result(metrics):
    out={}
    for label,comparison in metrics['contrasts'].items():
        r=integrate(comparison['histogram'])
        require(abs(r['mean']-comparison['gap'])<1e-12,'Wrong paired mean')
        out[label]=r
    return out


if __name__=='__main__':
    summary=result(read(RESULTS/'metrics.json'))
    print(summary)
    write(RESULTS/'exact.json',summary)
