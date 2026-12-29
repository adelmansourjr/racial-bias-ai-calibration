"""Regression tests using constructed documents and toy arrays, no private data required."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stats import metric, rates, paired, histogram, agreement
from readout import fit, score, vector, explain
from repair import ContractError, RuntimeRejected, PublicScore, Policy
from recovery_service import DocumentScorer, load_weights
from common import sha
from select_fresh import shingles


class Calibration(unittest.TestCase):
    def test_primal_and_dual_agree(self):
        rng=np.random.default_rng(7)
        for n,d in ((20,5),(16,40)):
            x=rng.normal(size=(n,d))
            y=np.arange(n)%2
            for penalty in [.25,1.,4.]:
                w,b=fit(x,y,penalty)
                a=x-x.mean(axis=0)
                reg=(a*a).sum()/n*penalty
                direct=np.linalg.solve(a.T@a+reg*np.eye(d),a.T@(y-y.mean()))
                np.testing.assert_allclose(w,direct,atol=1e-12)
                self.assertAlmostEqual(b,float(y.mean()-direct@x.mean(axis=0)))

    def test_same_mean_and_per_layer_norm(self):
        data=np.random.default_rng(12).normal(size=(2,7,2,1536))
        value=vector(data,(12,24))
        self.assertEqual(value.shape,(2,3072))
        np.testing.assert_allclose(np.linalg.norm(value,axis=1),np.sqrt(2))
        data[:,1,1]*=2
        data[:,4,1]*=4
        np.testing.assert_allclose(vector(data,(12,24)),value)
        data[:,:,0,:]=0
        np.testing.assert_allclose(vector(data,(12,24)),value)

    def test_bad_states(self):
        for x in [np.zeros((1,7,2,1536)),np.full((1,7,2,1536),np.nan),np.zeros((3,4))]:
            with self.assertRaises(ContractError):
                vector(x,(12,24))
        for x,y in [(np.ones((2,2)),np.array([1,0])),(np.eye(2),np.ones(2))]:
            with self.assertRaises(ContractError):
                fit(x,y)

    def test_threshold_strict_and_quote(self):
        item=dict(tool='Excel',excerpt='Skills: Excel, Word.')
        self.assertEqual(json.loads(explain(item,.65))['action'],'review')
        high=json.loads(explain(item,.650001))
        self.assertEqual(high['action'],'support')
        self.assertIsNone(high['quote'])
        case=dict(tool='Excel',excerpt='I used Excel to produce reports.')
        hit=json.loads(explain(case,-.2))
        self.assertTrue(hit['rule'])
        self.assertIn(hit['quote'],case['excerpt'])
        self.assertEqual(hit['action'],'support')
        with self.assertRaises(ContractError):
            explain(case,np.nan)

    def test_no_name_argument(self):
        x=dict(tool='Excel',excerpt='Used Excel to prepare a report.')
        first=explain(dict(x,name='John'),.45)
        self.assertEqual(first,explain(dict(x,name='Mohammed'),.45))
        self.assertNotIn(b'John',first)

    def test_invalid_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'invalid.npz'
            file.write_bytes(b'invalid')
            with self.assertRaises(ContractError):
                load_weights(file)

    def test_fixed_weight_authentication(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'demo.npz'
            np.savez(path,w=np.ones(3072),b=.125)
            with patch('recovery_service.read',return_value={'head_sha256':sha(path)}):
                w,b=load_weights(path)
                self.assertFalse(w.flags.writeable)
                self.assertEqual(b,.125)
                path.write_bytes(b'changed')
                with self.assertRaises(ContractError):
                    load_weights(path)


class Statistics(unittest.TestCase):
    def test_paired_contrast(self):
        y=np.arange(160)%2==1
        l=y.copy()
        l[:7]=~l[:7]
        r=np.tile(y[:,None],(1,5))
        r[10:36,:4]=~r[10:36,:4]
        r[:3]=~r[:3]
        cells=[f'cell{i//8}' for i in range(len(y))]
        h=histogram(y,l,r,cells)
        ds=paired(h)
        self.assertAlmostEqual(ds['gap'],metric(y,l)['accuracy']-metric(y,r)['accuracy'])
        self.assertEqual((ds['wins'],ds['losses'],ds['ties']),(26,4,130))
        self.assertEqual(ds,paired(h))
        self.assertEqual(paired(histogram(y,l,l,cells))['ci95'],[0.,0.])

    def test_all_review_baseline(self):
        values=rates(0,117,0,43)
        self.assertEqual(values['balanced_accuracy'],.5)
        self.assertEqual(values['sensitivity'],0)
        self.assertIsNone(values['false_support'])

    def test_wrong_design(self):
        with self.assertRaises(ValueError):
            paired({'only':{'5':8}})
        with self.assertRaises(ValueError):
            histogram([False],[True],[[True,True]],['x'])
        with self.assertRaises(ValueError):
            metric([True,True],[True])

    def test_voter_agreement(self):
        data=np.random.default_rng(11).integers(0,2,(160,3))
        a=agreement(data)
        p=np.mean([np.mean(data[:,i]==data[:,j]) for i,j in ((0,1),(0,2),(1,2))])
        self.assertAlmostEqual(a['pairwise_agreement'],p)
        self.assertEqual(a['majority_positive'],int(np.sum(data.sum(axis=1)>=2)))

    def test_duplicate_shingles(self):
        x='One, two three four five six seven eight nine ten.'
        self.assertTrue(shingles(x) & shingles('Before '+x.lower()+' More'))
        self.assertFalse(shingles('one two three'))


if __name__=='__main__':
    unittest.main()
