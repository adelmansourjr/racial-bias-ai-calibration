"""Use archived cases only. Development cross-validation is exploratory."""
from common import *
from readout import vector, fit, explain
import numpy as np


def cross(x,y,t):
    pred=np.zeros(len(t))
    for key in sorted(set(t)):
        h=t==key
        w,b=fit(x[~h],y[~h])
        pred[h]=x[h]@w+b
    return pred


def confusion(a,y):
    return dict(tp=int(sum(a&y)),tn=int(sum(~a&~y)),fp=int(sum(a&~y)),fn=int(sum(~a&y)),
                correct=int(sum(a==y)),n=len(y))


def main():
    data=np.load(PRIVATE/'train.npz',allow_pickle=False)
    cases=list(training())
    t=np.array([i['tool'] for i,_,_ in cases])
    y=np.array([v for _,v,_ in cases])
    require(np.array_equal(y,data['y']) and len(y)==131,'Training mismatch')
    x=vector(data['x'],(12,24))
    u=vector(data['x'],(24,))
    s=cross(x,y,t)
    s24=cross(u,y,t)
    m=data['z'][:,0]-data['z'][:,1]
    rule=np.array([json.loads(explain(i,0.))['rule'] for i,_,_ in cases])
    out={}
    for name,a in dict(original=m>0,threshold=m>.5,rule=rule,activation=s>.5,block24=s24>.5,
                       combined=(s>.65)|rule).items():
        out[name]=dict(all=confusion(a,y),historical=confusion(a[:119],y[:119]))
    w,b=fit(x,y)
    w24,b24=fit(u,y)
    path=PRIVATE/'head.npz'
    with path.open('xb') as f:
        np.savez(f,w=w,b=b,w24=w24,b24=b24)
    write(RESULTS/'development.json',dict(exploratory_leave_tool_out=out,head_sha256=sha(path),
         train_sha256=sha(PRIVATE/'train.npz'),train_cases=131,primary_layers=[12,24],
         scoring='Support when a v3 phrase is found or the ridge score strictly exceeds 0.65.'))
    print(out)


if __name__=='__main__':
    main()
