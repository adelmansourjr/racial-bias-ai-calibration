"""Keep the prior checkpoint, named route, internal routing and prompt intact."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREV = ROOT/'nameguard-full-name-study'
STORE, OUT = HERE/'local-private', HERE/'results'
sys.path.insert(0,str(PREV))
from sampling import (PANEL, TOOLS, SOURCE, match_skill, read, write, sha, require, snippet,
                      digest, norm, shingles, NEARBY)
import lock as previous
from run_large import Record, Route, load_weights
from common import (FixtureReviews, BoundService, MANIFEST, load_pinned, prompt, prompt_source, LAYERS)
from evaluate import reviewed
from repair import Policy
from readout import score

DEV_N, TEST_N = 1000, 1000
SEED = 38151


def old_data():
    previous.validate()
    rows = previous.cohort()
    labels = np.asarray(previous.votes(rows)).sum(axis=1) >= 2
    return rows, labels


class LocalPools(Record):
    """Pool only relative to the approved evidence suffix, never the applicant name."""
    def bind(self, policy, item):
        tail = policy.runs[-1]
        offsets = self._tokenizer.backend_tokenizer.encode(tail, add_special_tokens=False)
        require(tuple(offsets.ids)==policy.target[-len(offsets.ids):], 'Suffix drift')
        start = tail.index('\nBEGIN CV EXCERPT\n')+len('\nBEGIN CV EXCERPT\n')
        text = item['excerpt']
        require(tail[start:start+len(text)] == text, 'Unbound excerpt')
        mentions = list(match_skill(item['tool']).finditer(text))
        require(bool(mentions),'Missing tool')
        centre = min(mentions,key=lambda m:abs(m.start()+m.end()-len(text)))
        def span(lo, hi):
            slots = [j-len(offsets.ids) for j,(a,b) in enumerate(offsets.offsets)
                     if a < start+hi and b > start+lo]
            require(slots and slots[-1] < -1,'Invalid pool')
            return slots[0], slots[-1]+1
        self.begin, self.end = span(0,len(text))
        a,b = span(centre.start(),centre.end())
        self.left, self.right = max(self.begin,a-3), min(self.end,b+10)
        self.suffix = tuple(offsets.ids[self.begin:])

    def forward(self, route):
        import mlx.core as mx
        bank = route.original+route.extra
        require(tuple(bank[i] for i in route.take[self.begin:]) == self.suffix,'Unaligned suffix')
        self.local = []
        value = super().forward(route)
        self.extra = np.asarray(mx.stack(self.local)).copy()
        require(self.extra.shape==(7,2,1536) and np.isfinite(self.extra).all(),'Bad extra features')
        return value

    def _emit(self, stage, value):
        if stage in [f'block_{i}' for i in LAYERS] or stage == 'final_hidden':
            import mlx.core as mx
            v = value[0].astype(mx.float32)
            self.local.append(mx.stack([mx.mean(v[self.begin:self.end],axis=0),
                                        mx.mean(v[self.left:self.right],axis=0)]))
        super()._emit(stage,value)

    def pools(self):
        return np.concatenate((self.features(),self.extra),axis=1)


def instance(engine, reviews, item):
    target, anchor, issue = reviewed(reviews,engine._tokenizer,item,prompt(item))
    service = BoundService(engine,reviews.authority,anchor)
    require(service._policy.target==target,'Policy mismatch')
    engine.bind(service._policy,item)
    return service,issue
