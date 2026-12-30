from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exact import power, exact, load


class ExactTests(unittest.TestCase):
    def test_direct_expansion(self):
        for weights in [[1,2,1],[3,0,2],[1],[4,3,2,1]]:
            for n in range(1,6):
                expected = [0]*(1+n*(len(weights)-1))
                for seq in product(range(len(weights)), repeat=n):
                    count = 1
                    for i in seq:
                        count *= weights[i]
                    expected[sum(seq)] += count
                self.assertEqual(power(weights,n), expected)

    def test_released_histograms(self):
        path = Path(__file__).resolve().parents[1] / 'results'
        self.assertEqual(exact(load(path/'paired.csv')),[240,431])
        self.assertEqual(exact(load(path/'named_head.csv')),[-38,8])
