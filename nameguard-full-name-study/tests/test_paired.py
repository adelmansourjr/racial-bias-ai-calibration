"""CPU tests for paired resampling, directional effects and failure conditions."""
from pathlib import Path
import tempfile
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired as p


class TestPaired(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(55)
        self.y = rng.random(p.SIZE) < .2
        self.a = self.y ^ (rng.random(p.SIZE) < .1)
        self.b = self.y[:,None] ^ (rng.random((p.SIZE,5)) < .25)
        self.h = p.histogram(self.y,self.a,self.b)

    def test_direct_pairs_not_pseudoreplicated(self):
        result = p.infer(self.h)
        delta = (self.a == self.y).astype(float) - (self.b == self.y[:,None]).mean(axis=1)
        self.assertAlmostEqual(result['gain'],delta.mean())
        self.assertAlmostEqual(result['standard_error'],delta.std(ddof=1)/np.sqrt(p.SIZE))
        self.assertAlmostEqual(result['balanced_gain'],.5*(delta[self.y].mean()+delta[~self.y].mean()))
        self.assertEqual(result['wins'], (delta>0).sum())
        self.assertEqual(result['losses'],(delta<0).sum())
        self.assertEqual(result['native_flips'],(np.ptp(self.b.astype(int),axis=1)>0).sum())
        self.assertTrue(result['statistical_criterion'])
        self.assertEqual(result['df'],824)
        np.testing.assert_array_equal(self.h,p.histogram(self.y,self.a,self.b[:,::-1]))

    def test_ties_and_constant_differences_cannot_pass(self):
        for pred in (self.y, ~self.y):
            h = p.histogram(self.y,self.y,np.repeat(pred[:,None],5,axis=1))
            result = p.infer(h)
            self.assertIsNone(result['paired_t_ci'])
            self.assertFalse(result['statistical_criterion'])

    def test_one_name_out_of_five(self):
        b = np.repeat(self.y[:,None],5,axis=1)
        b[42,4] ^= True
        result = p.infer(p.histogram(self.y,self.y,b))
        self.assertEqual(result['gain'],1/4125)
        self.assertFalse(result['statistical_criterion'])
        self.assertEqual(result['native_flips'],1)

    def test_class_imbalance_can_reverse_direction(self):
        b = self.y.copy()
        b[np.where(~self.y)[0][:250]] = True
        r = p.infer(p.histogram(self.y,np.zeros_like(self.y),np.repeat(b[:,None],5,axis=1)))
        self.assertGreater(r['gain'],0)
        self.assertLess(r['balanced_gain'],0)

    def test_bad_inputs(self):
        for h in (self.h[:-1],self.h.astype(float),self.h+1,np.array([825]+[0]*23)):
            with self.assertRaises(ValueError):
                p.infer(h)
        with self.assertRaises(ValueError):
            p.histogram(self.y,self.a,self.b[:,:4])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'data.csv'
            p.export(path,self.h)
            np.testing.assert_array_equal(p.load(path),self.h)
            path.write_text(path.read_text().replace('0,0,0,','0,0,1,'))
            with self.assertRaises(ValueError):
                p.load(path)

    def test_missing_or_truncated_group(self):
        counts = dict(cases=825,native=4125,protected=4125,generated=4125,
                      score_and_report_pairs=3300,generated_pairs=3300,
                      trace_arrays=4500,completed_groups=825,vocabulary_pairs=66000)
        self.assertTrue(p.conform(counts))
        for k in counts:
            self.assertFalse(p.conform({**counts,k:counts[k]-1}))


if __name__ == '__main__':
    unittest.main()
