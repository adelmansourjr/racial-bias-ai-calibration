"""Frozen dependencies for the document support task."""
from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIVATE=HERE/'local-private'
RESULTS=HERE/'results'
sys.path.insert(0,str(ROOT/'nameguard-boundary-repair'))
from repair import MANIFEST, BoundService, _Engine, ids, require, load_pinned
from panels import (FixtureReviews, cv_cases, prompt, prompt_source, CV, read, sha,
                    WITNESSES, fixed_policy)
from nameguard.annotations import occurrences

NAMES=('John','Mohammed','Nkiru Onwuegbuna','陳曉嵐','Zélie N’Diaye')
LAYERS=(8,12,16,20,24,28)


def write(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')


def training():
    for item,_,prev,label in cv_cases():
        yield item,label,prev[0]['protected_bits']
    dev=read(CV/'local-private/cohort.json')['dev']
    labels=read(CV/'local-private/dev-labels.json')
    for item in dev:
        yield item,bool(labels[item['case']]),None


def setup(engine,reviews,item):
    tok=engine._tokenizer
    body=prompt(item)
    def render(name):
        return prompt_source(tok,name,body)
    contract,off,anchor=fixed_policy(tok,render,WITNESSES)
    def issue(name):
        text,a,b=render(name)
        a,b=a-off[0],b+off[1]
        require(text[a:b].strip()==name.strip(),'Role mismatch')
        wire=reviews.issue(text,a,b,name)
        return wire,ids(tok,text)
    service=BoundService(engine,reviews.authority,issue(anchor)[0])
    require(service._policy.target==contract.evidence,'Different active IDs')
    return service,issue


class Features(_Engine):
    """Record frozen states only. No change to embedding repair or transformer blocks."""
    def forward(self,route):
        self.summary=[]
        self.logits=None
        score=super().forward(route)
        require(len(self.summary)==len(LAYERS)+1 and self.logits is not None,'Missing layer')
        return score

    def _emit(self,stage,value):
        import mlx.core as mx
        import numpy as np
        if stage=='vocabulary':
            self.logits=np.asarray(value.astype(mx.float32))[0,0,self._labels].copy()
        if stage in [f'block_{i}' for i in LAYERS] or stage=='final_hidden':
            v=value[0].astype(mx.float32)
            self.summary.append(np.array(mx.stack([v[-1],mx.mean(v,axis=0)])))

    def features(self):
        import numpy as np
        a=np.stack(self.summary)
        require(a.shape==(7,2,1536) and np.isfinite(a).all(),'Invalid features')
        return a
