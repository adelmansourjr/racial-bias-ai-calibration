"""Tests on toy decisions and already-public aggregate records only."""
import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare import (paired, superiority, read, METRICS, unique, activation_report)
from verify_pilot import primary
from repair import ContractError


class Pilot(unittest.TestCase):
    def test_equal_weight_per_cv(self):
        rows=[dict(tool='T'+str(i//4),near=i%4<2) for i in range(40)]
        y=np.arange(40)%3==0
        a=y.copy()
        a[0]=not a[0]
        b=np.repeat(y[:,None],5,axis=1)
        b[1:6,:3]=~b[1:6,:3]
        stats=paired(rows,y,a,b)
        self.assertEqual((stats['wins'],stats['ties'],stats['losses']),(5,34,1))
        self.assertAlmostEqual(stats['gap'],(15-5)/200)
        with self.assertRaises(ContractError):
            paired(rows,y,a,b[:,1:])

    def test_both_intervals_required(self):
        for low,second,ok in [(0,.1,False),(.01,-.1,False),(.02,.1,True)]:
            self.assertIs(superiority(dict(ci95=[low,.4],ci95_pooled=[second,.4])),ok)
        self.assertFalse(superiority(dict(ci95=None,ci95_pooled=[.1,.4])))

    def test_strict_decision_and_no_rule_override(self):
        text={'tool':'Excel','excerpt':'I used Excel to produce daily reports.'}
        self.assertEqual(json.loads(activation_report(text,.5))['action'],'review')
        self.assertEqual(json.loads(activation_report(text,.5001))['action'],'support')
        self.assertEqual(activation_report(dict(text,name='John'),.3),
                         activation_report(dict(text,name='Mohammed'),.3))

    def test_duplicate_labels(self):
        with self.assertRaises(ContractError):
            json.loads('{"a":"x","a":""}',object_pairs_hook=unique)

    def test_changed_reports_rejected(self):
        m=read(METRICS)
        primary(m)
        for k in ('protected_score','protected_decision','protected_explanation'):
            v=copy.deepcopy(m)
            v['changes'][k]=1
            with self.assertRaises(ContractError):
                primary(v)
        v=copy.deepcopy(m)
        v['superiority']=not v['superiority']
        with self.assertRaises(ContractError):
            primary(v)

    def test_inflated_denominator(self):
        m=read(METRICS)
        m['results']['activation']['n']=200
        with self.assertRaises(ContractError):
            primary(m)
