import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import inference as stats
from fit import cross_predictions, ridge, vector, BASE, PENALTY
from readout import vector as old_vector

class Checks(unittest.TestCase):
    def test_old_path(self):
        g=np.random.default_rng(12)
        x=g.standard_normal((45,7,4,1536)).astype('float32')
        np.testing.assert_array_equal(vector(x,BASE),old_vector(x[:,:,:2],(12,24)))

    def test_fit_held_out(self):
        g=np.random.default_rng(56)
        x=g.standard_normal((60,340))
        y=g.random(60)<.35
        f=np.arange(60)%5
        pred=cross_predictions(x,y,f)
        for i,pen in enumerate(PENALTY):
            for k in range(5):
                w,b=ridge(x[f!=k],y[f!=k],pen)
                np.testing.assert_allclose(pred[i,f==k],x[f==k]@w+b,atol=1e-12)

    def setUp(self):
        self.quota={'A':30,'B':970}
        self.tools=np.array(['A']*30+['B']*970)
        g=np.random.default_rng(221)
        self.y=g.random(1000)<.35
        self.a=self.y^(g.random(1000)<.08)
        self.b=self.y[:,None]^(g.random((1000,5))<.18)

    def test_mixed_names(self):
        y,a,b,t=self.y,self.a,self.b,self.tools
        cells=stats.counts(y,a,b,t)
        r=stats.infer(cells,self.quota)
        d=(a==y).astype(float)-(b==y[:,None]).mean(axis=1)
        self.assertAlmostEqual(r['gain'],d.mean())
        self.assertAlmostEqual(r['balanced_gain'],(d[y].mean()+d[~y].mean())/2)
        self.assertAlmostEqual(r['standard_error']**2,sum(
              np.var(d[t==key],ddof=1)*n/1000**2 for key,n in self.quota.items()))
        self.assertTrue(r['positive_intervals'])
        self.assertEqual(r['named_flips'],np.sum((b!=b[:,:1]).any(axis=1)))
        self.assertEqual(stats.counts(y,a,b[:,::-1],t),cells)

    def test_no_independent_names(self):
        b=np.repeat(self.a[:,None],5,axis=1)
        table=stats.counts(self.y,self.a,b,self.tools)
        r=stats.infer(table,self.quota)
        self.assertFalse(r['positive_intervals'])
        self.assertIsNone(r['t95'])
        self.assertEqual(r['gain'],0)
        table['B'][0]+=1
        with self.assertRaises(ValueError):
            stats.infer(table,self.quota)
        with self.assertRaises(ValueError):
            stats.counts(self.y,self.a,b[:,:4],self.tools)
