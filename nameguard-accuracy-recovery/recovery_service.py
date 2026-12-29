"""Operator-owned, single-evidence scoring. A caller supplies a signed variant only."""
from pathlib import Path
import threading
from io import BytesIO
import hashlib
import json

import numpy as np
from common import (BoundService, Features, load_pinned, MANIFEST, PRIVATE, RESULTS,
                    prompt, prompt_source, read, require, sha, fixed_policy, WITNESSES)
from repair import DualReviewAuthority, RuntimeRejected
from readout import score, explain
from select_fresh import TOOLS


def activation_report(item,s):
    """Standalone secondary classifier. Never infer an evidence quote from a score."""
    require(np.isfinite(s),'Nonfinite activation score')
    hit=s>.5
    reason=('The protected activation score exceeded the 0.5 cutoff.'
            if hit else 'The protected activation score did not exceed the 0.5 cutoff.')
    return json.dumps(dict(tool=item['tool'],score=s,threshold=.5,quote=None,
                           action='support' if hit else 'review',reason=reason,
                           method='activation_only'),ensure_ascii=False,allow_nan=False,
                      sort_keys=True).encode()


def load_weights(path):
    expected=read(RESULTS/'development.json')['head_sha256']
    snapshot=path.read_bytes()
    require(hashlib.sha256(snapshot).hexdigest()==expected,'Head integrity check failed')
    with np.load(BytesIO(snapshot),allow_pickle=False) as data:
        w,b=data['w'],float(data['b'])
    require(w.shape==(3072,) and np.isfinite(w).all() and np.isfinite(b),'Invalid fitted head')
    w.flags.writeable=False
    return w,b


class _Snapshot:
    """Take a private copy while BoundService still owns the model gate."""
    def __init__(self,engine):
        self._engine=engine
        self._tokenizer=engine._tokenizer
        self._states=None

    def forward(self,route):
        self._states=None
        value=self._engine.forward(route)
        self._states=self._engine.features().copy()
        return value

    def take(self):
        states,self._states=self._states,None
        require(states is not None,'Missing protected feature snapshot')
        return states


class DocumentScorer:
    """Bind both scoring branches to the same document. One engine per instance."""
    def __init__(self,engine,authority,anchor,tool,excerpt,weights,verify):
        require(type(tool) is str and tool in TOOLS and type(excerpt) is str and
                0<len(excerpt)<=4096 and not any(s in excerpt for s in
                ('<|','BEGIN CV EXCERPT','END CV EXCERPT')),'Unsupported excerpt')
        self._item={'tool':tool,'excerpt':excerpt}
        self._engine=engine
        self._verify=verify
        self._weights=weights
        self._lock=threading.Lock()
        tok=engine._tokenizer
        body=prompt(self._item)
        render=lambda name: prompt_source(tok,name,body)
        contract,(left,right),fitting=fixed_policy(tok,render,WITNESSES)
        template,a,b=render(fitting)
        self._snapshot=_Snapshot(engine)
        self._service=BoundService(self._snapshot,authority,anchor)
        policy=self._service._policy
        require(policy.runs==(template[:a-left],template[b+right:]) and policy.target==contract.evidence,
                'Source rule and Qwen must use the same approved document')

    def assess(self,wire):
        """The primary hybrid, with its source evidence when available."""
        return self.assess_both(wire)[0]

    def assess_activation(self,wire):
        """The secondary 0.5 activation-only decision, with a threshold explanation."""
        return self._assess(wire,activation_only=True)[1]

    def assess_both(self,wire):
        """Compare both fixed endpoints from one protected forward."""
        return self._assess(wire,activation_only=False)

    def _assess(self,wire,activation_only):
        if not self._lock.acquire(blocking=False):
            raise RuntimeRejected('Busy')
        try:
            self._service.score(wire)
            try:
                s=score(self._snapshot.take(),self._weights)
                primary=None if activation_only else explain(self._item,s)
                return primary,activation_report(self._item,s)
            except BaseException as exc:
                self._service.close()
                if isinstance(exc,(SystemExit,KeyboardInterrupt)):
                    raise
                raise RuntimeRejected('Readout failed. Rebuild service.') from None
        finally:
            self._lock.release()

    def verify_close(self):
        with self._lock:
            self._service.close()
            digest=self._engine.verify_parameters()
            self._verify()
            return digest


def open_scorer(checkpoint,keys,anchor,tool,excerpt,head=PRIVATE/'head.npz'):
    """Trusted host API. Get signed anchor/variants from separate reviewers."""
    weights=load_weights(Path(head))
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    return DocumentScorer(Features(model,tok),DualReviewAuthority(keys),
                          anchor,tool,excerpt,weights,verify)
