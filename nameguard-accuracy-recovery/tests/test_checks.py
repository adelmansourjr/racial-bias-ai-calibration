from collections import Counter
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exact import distribution, integrate
from sensitivity import bounds, flips_to_nonpositive


class Robustness(unittest.TestCase):
    def test_compare_with_enumeration(self):
        x,y=[-5,2],[0,0,3]
        expected=Counter(sum(r) for r in product(x,x,y,y,y))
        self.assertEqual(distribution([Counter(x),Counter(y)]),dict(expected))
        with self.assertRaises(ValueError):
            distribution([{'0':-1,'1':3}])

    def test_no_variation(self):
        rows={i:{'-3':8} for i in range(20)}
        self.assertEqual(integrate(rows),dict(mean=-.6,ci95=[-.6,-.6]))

    def test_label_extrema(self):
        x=[2,0,-1,-5,3]
        results=[sum(v*s for v,s in zip(x,signs)) for signs in product((-1,1),repeat=len(x))]
        self.assertEqual(bounds(x),(min(results),max(results)))

    def test_any_label_flip_minimum(self):
        for xs in product((-3,0,1,4),repeat=4):
            best=min(signs.count(-1) for signs in product((-1,1),repeat=4)
                     if sum(x*y for x,y in zip(xs,signs))<=0)
            self.assertEqual(flips_to_nonpositive(xs),best)
