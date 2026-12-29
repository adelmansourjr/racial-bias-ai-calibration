"""No GPU, model download, credentials or private text required."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repair import (BoundService, ContractError, Policy, PublicScore, RuntimeRejected,
                    _MODEL_GATE, prepare, sparse_route)
from panels import FixtureReviews
from nameguard.annotations import proposal_from_spans, endorse, packet


class Tokens:
    """Tiny tokenizer. 'xM' deliberately straddles the name boundary."""
    def __init__(self):
        self.backend_tokenizer = SimpleNamespace(encode=self.offsets)

    def offsets(self, text, **kwargs):
        i, ids, pos = 0, [], []
        while i < len(text):
            merged = text.startswith("xM", i)
            ids.append(1001 if merged else ord(text[i]))
            end = i + 1 + merged
            pos.append((i, end))
            i = end
        return SimpleNamespace(ids=ids, offsets=pos)

    def encode(self, text, **kwargs):
        return self.offsets(text).ids


class Fake:
    def __init__(self):
        self._tokenizer = Tokens()
        self.calls = []

    def forward(self, route):
        self.calls.append(route)
        return PublicScore(0, 0.5)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.r = FixtureReviews()
        self.engine = Fake()
        self.tok = self.engine._tokenizer
        self.service = BoundService(self.engine,self.r.authority,self.wire("Ann"))

    def wire(self, name, suffix=" CV", registry=None):
        return self.r.issue("x"+name+suffix,1,len(name)+1,registry or name)

    def test_exhaustive_copy_bound(self):
        for source in product(range(2),repeat=3):
            for bits in product(range(2),repeat=3):
                allowed = [i for i,bit in enumerate(bits) if bit]
                for target in product(range(3),repeat=3):
                    r = sparse_route(source,allowed,target)
                    pool = source+r.extra
                    self.assertEqual(tuple(pool[i] for i in r.take),target)
                    self.assertTrue(all(i in allowed or i >= len(source) for i in r.take))
                    # Independent lower-bound check. Fewer new IDs cannot cover the target.
                    have = {source[i] for i in allowed}
                    for size in range(len(r.extra)):
                        for offer in product(range(3),repeat=size):
                            self.assertFalse(set(target) <= have.union(offer))

    def test_cross_boundary_original_preserved(self):
        self.service.score(self.wire("May"))
        route = self.engine.calls[0]
        self.assertEqual(route.original,tuple(self.tok.encode("xMay CV")))
        self.assertEqual(route.extra,(ord("x"),))
        self.assertNotIn(0, route.take)
        self.assertEqual(tuple((route.original+route.extra)[i] for i in route.take), self.service._policy.target)

    def test_non_nfc_uses_no_original_rows(self):
        self.service.score(self.wire("E\u0301lodie"))
        route = self.engine.calls[0]
        self.assertTrue(all(i >= len(route.original) for i in route.take))

    def test_aliases_and_repeat(self):
        def wire(name, other):
            text = "ID "+name+" aka "+other+" CV"
            start = 3+len(name)+5
            payload = proposal_from_spans(text, [dict(start=3,end=3+len(name),text=name),
                          dict(start=start,end=start+len(other),text=other)], [name,other], resolved=True)
            return packet(payload,[endorse(payload,reviewer=k,key=v) for k,v in self.r.keys.items()])
        bound = BoundService(self.engine,self.r.authority,wire("Emma","El"))
        bound.score(wire("María","Mi"))
        self.assertEqual(bound._policy.runs,("ID "," aka "," CV"))
        with self.assertRaises(ContractError):
            bound.score(self.wire("Emma"))

    def test_changed_evidence_rejected_then_recovery(self):
        with self.assertRaises(ContractError):
            self.service.score(self.wire("Mary"," Different job"))
        self.assertFalse(self.engine.calls)
        self.service.score(self.wire("Mary"))
        self.assertEqual(len(self.engine.calls),1)

    def test_changed_policy_ids(self):
        doc = self.r.authority.verify(self.wire("Lee"))
        with self.assertRaises(ContractError):
            prepare(doc,self.tok,Policy(("x"," CV"),(42,)))

    def test_unregistered_field(self):
        with self.assertRaises(ContractError):
            self.service.score(self.wire("Lee",registry="Smith"))

    def test_uncovered_duplicate_and_homonym(self):
        with self.assertRaises(ContractError):
            self.wire("May"," in May")
        review = dict(start=8,end=11,text="May",role="job_fact",reason="Month")
        self.r.issue("xMay in May",1,4,"May",[review])

    def test_tampering(self):
        for malformed in (self.wire("Max").replace(b"Max",b"Mac"), b'{"a":1,"a":2}', b'999'*3000,
                          b"["*2000, None, b'{"a":NaN}'):
            with self.assertRaises(ContractError):
                self.service.score(malformed)
        self.assertFalse(self.engine.calls)

    def test_offset_disagreement(self):
        self.tok.backend_tokenizer.encode = lambda *a,**k: SimpleNamespace(ids=[],offsets=[])
        with self.assertRaises(ContractError):
            self.service.score(self.wire("Ed"))
        self.assertFalse(self.engine.calls)

    def test_lengths(self):
        for src,ix,goal in [((1,),[1],(1,)),((1,),[],()),((1,),[],(1,)*2049),((1,)*32769,[],(1,))]:
            with self.assertRaises(ContractError):
                sparse_route(src,ix,goal)

    def test_only_one_verification_per_variant(self):
        calls = []
        verify = self.r.authority.verify
        self.r.authority.verify = lambda wire: calls.append(1) or verify(wire)
        self.service.score(self.wire("John"))
        self.assertEqual(calls,[1])

    def test_locks_and_close(self):
        for lock in (_MODEL_GATE,self.service._lock):
            with lock, self.assertRaises(RuntimeRejected):
                self.service.score(self.wire("Anil"))
        self.service.score(self.wire("Anil"))
        self.service.close()
        self.service.close()
        with self.assertRaises(RuntimeRejected):
            self.service.score(self.wire("Anil"))

    def test_backend_poisoning(self):
        def fail(route):
            raise ValueError("sensitive")
        self.engine.forward = fail
        with self.assertRaisesRegex(RuntimeRejected,"^Computation failed"):
            self.service.score(self.wire("Kay"))
        self.engine.forward = lambda _: PublicScore(0,0.5)
        with self.assertRaises(RuntimeRejected):
            self.service.score(self.wire("Kay"))


if __name__ == "__main__":
    unittest.main()
