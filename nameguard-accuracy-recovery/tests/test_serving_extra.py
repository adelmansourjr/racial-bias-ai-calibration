"""Exercise signed requests through the real service with a CPU-only toy engine."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FixtureReviews, prompt, prompt_source
from recovery_service import DocumentScorer
from repair import BoundService, ContractError, PublicScore, RuntimeRejected


class CharacterTokenizer:
    """Exact code-point offsets make the expected public stream independent of BPE."""
    def __init__(self):
        self.backend_tokenizer = SimpleNamespace(encode=self.with_offsets)

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]['content']

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def with_offsets(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=self.encode(text),
                               offsets=[(i, i+1) for i in range(len(text))])


class Serving(unittest.TestCase):
    def setUp(self):
        self.reviews = FixtureReviews()
        self.tok = CharacterTokenizer()
        self.states = np.ones((7, 2, 1536))
        self.engine = SimpleNamespace(
            _tokenizer=self.tok,
            forward=Mock(return_value=PublicScore(0., .5)),
            features=Mock(return_value=self.states),
            verify_parameters=Mock(return_value='verified'))
        self.verify = Mock()
        self.item = dict(tool='Excel', excerpt='Skills include Excel and Outlook.')
        self.anchor = self.issue('Jules', self.item)
        self.w = np.zeros(3072)
        self.w[0] = 1.
        self.service = self.bind(self.item, self.anchor)

    def issue(self, name, item):
        text, a, b = prompt_source(self.tok, name, prompt(item))
        return self.reviews.issue(text, a, b, name)

    def bind(self, item, anchor):
        return DocumentScorer(self.engine, self.reviews.authority, anchor,
                              item['tool'], item['excerpt'],
                              (self.w, .25), self.verify)

    def test_document_binding_and_recoverable_rejection(self):
        for changed in (dict(self.item, tool='SQL'),
                        dict(self.item, excerpt='Used Excel to prepare reports.')):
            with self.assertRaises(ContractError):
                self.bind(changed, self.anchor)
            with self.assertRaises(ContractError):
                self.service.assess(self.issue('John', changed))
        with self.assertRaises(ContractError):
            self.service.assess(self.anchor.replace(b'Jules', b'Julia'))
        self.engine.forward.assert_not_called()
        self.engine.features.assert_not_called()
        self.assertEqual(json.loads(self.service.assess(self.anchor))['action'], 'review')
        self.engine.forward.assert_called_once()

    def test_two_endpoint_reports_and_threshold(self):
        self.states.fill(0.)
        self.states[:,:,0]=1
        self.service._weights=(self.w,-.5)
        hybrid,activation=self.service.assess_both(self.anchor)
        self.assertEqual(json.loads(activation)['score'],.5)
        self.assertEqual(json.loads(activation)['action'],'review')
        self.assertEqual(self.service.assess_activation(self.anchor),activation)
        self.assertEqual(self.service.assess(self.anchor),hybrid)
        self.service._weights=(self.w,-.45)
        a,b=map(json.loads,self.service.assess_both(self.anchor))
        self.assertEqual((a['action'],b['action']),('review','support'))
        self.assertEqual(a['score'],b['score'])
        self.assertIsNone(b['quote'])

    def test_signed_name_variants_preserve_public_stream(self):
        answers = []
        for name in ('John', 'Le\u0301a'):
            answers.append(self.service.assess(self.issue(name, self.item)))
            route = self.engine.forward.call_args.args[0]
            text, a, b = prompt_source(self.tok, name, prompt(self.item))
            self.assertEqual(route.original, tuple(map(ord, text)))
            pool = route.original + route.extra
            self.assertEqual(''.join(chr(pool[i]) for i in route.take), text[:a]+text[b:])
        self.assertEqual(answers[0], answers[1])
        # For decomposed Unicode, the repair must avoid every original row.
        self.assertTrue(all(i >= len(route.original) for i in route.take))

    def test_shared_engine_keeps_own_features_after_gate_release(self):
        other = dict(self.item, excerpt='Skills include Excel and Word.')
        second_wire = self.issue('Tomas Vale', other)
        second = self.bind(other, second_wire)
        original_score = BoundService.score
        nested = []

        def forward(route):
            self.states.fill(0.)
            self.states[:, :, 0] = 1. if 'Outlook' in ''.join(map(chr, route.original)) else -1.
            return PublicScore(0., .5)

        def interleave(bound, wire):
            result = original_score(bound, wire)
            if wire == self.anchor:
                # Deterministically reuse the engine just after the model gate opens.
                nested.append(json.loads(second.assess(second_wire))['score'])
            return result

        self.engine.forward.side_effect = forward
        with patch.object(BoundService, 'score', interleave):
            first = json.loads(self.service.assess(self.anchor))
        self.assertEqual(nested, [-.75])
        self.assertEqual(first['score'], 1.25)

    def test_readout_failure_disables_subsequent_requests(self):
        self.states[1, 1, 0] = np.nan
        with self.assertRaises(RuntimeRejected):
            self.service.assess(self.anchor)
        self.states.fill(1.)
        with self.assertRaises(RuntimeRejected):
            self.service.assess(self.anchor)
        self.engine.forward.assert_called_once()
        self.engine.features.assert_called_once()

    def test_close_disables_even_if_checkpoint_verification_fails(self):
        self.verify.side_effect = RuntimeRejected('Checkpoint mismatch')
        with self.assertRaisesRegex(RuntimeRejected, 'Checkpoint mismatch'):
            self.service.verify_close()
        self.engine.verify_parameters.assert_called_once_with()
        self.verify.assert_called_once_with()
        with self.assertRaises(RuntimeRejected):
            self.service.assess(self.anchor)
        self.engine.forward.assert_not_called()
