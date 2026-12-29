"""Additional frozen linear readout and faithful reason rendering."""
import json
import numpy as np
from common import require, LAYERS
from evidence_v3 import verify_excerpt
from evidence import check_provenance


def vector(states, layers):
    """One feature row per excerpt. Each block contributes one unit vector."""
    blocks=np.asarray(states,dtype=np.float64)
    require(blocks.ndim==4 and blocks.shape[1:]==(7,2,1536),'Unexpected Qwen shape')
    a=blocks[:,[LAYERS.index(i) for i in layers],1,:]
    length=np.linalg.norm(a,axis=2,keepdims=True)
    require(np.isfinite(length).all() and (length>0).all(),'Invalid activation')
    return (a/length).reshape(len(a),-1)


def fit(x,y,penalty=1.0):
    """Ridge with unpenalized intercept. Normalize overall centered variance."""
    require(np.isfinite(x).all() and np.isfinite(y).all() and len(x)==len(y)
            and set(y)=={0,1} and penalty>0,'Invalid calibration data')
    a=x-x.mean(axis=0)
    gram=a@a.T
    scale=np.trace(gram)/len(y)
    require(np.isfinite(scale) and scale>0,'Constant calibration features')
    w=a.T@np.linalg.solve(gram+penalty*scale*np.eye(len(y)),y-y.mean())
    return w,float(y.mean()-x.mean(axis=0)@w)


def score(states,weights,layers=(12,24)):
    w,b=weights
    f=vector(states[None],layers)[0]
    s=float(w@f+b)
    require(np.isfinite(s),'Nonfinite support score')
    return s


def explain(item,s):
    """Needs only approved public evidence and the protected activation score."""
    excerpt,tool=item['excerpt'],item['tool']
    require(np.isfinite(s),'Invalid score')
    finding=verify_excerpt(excerpt,tool)
    require(check_provenance(excerpt,finding),'Invalid evidence provenance')
    span=finding.evidence
    hit=span is not None
    if hit:
        quote=excerpt[span.start:span.end]
        reason='The source rule found a tool-use phrase. Check its attribution against the quoted text.'
    elif s>.65:
        quote=None
        reason='The activation score exceeded the threshold. The source rule found no confirming phrase.'
    else:
        quote=None
        reason='No confirming phrase was found and the activation score did not exceed the threshold.'
    return json.dumps(dict(action='support' if hit or s>.65 else 'review',
                           tool=tool,score=s,threshold=.65,rule=hit,quote=quote,
                           reason=reason),ensure_ascii=False,allow_nan=False,sort_keys=True).encode()
