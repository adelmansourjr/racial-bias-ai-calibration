"""Audit the historical readout, using private development records only."""
import json
import struct
import numpy as np
from common import PRIVATE, RESULTS, training, require, read, sha
from readout import vector, explain
from fit_readout import confusion, cross
from select_fresh import TOOLS, shingles


def check():
    dataset=PRIVATE/'train.npz'
    head=PRIVATE/'head.npz'
    record=read(RESULTS/'development.json')
    require(sha(dataset)==record['train_sha256'] and sha(head)==record['head_sha256'],'Wrong training files')
    cases=list(training())
    labels=np.asarray([y for _,y,_ in cases])
    tools=np.asarray([item['tool'] for item,_,_ in cases])
    require(len(labels)==131 and labels.sum()==40 and labels[:119].sum()==36,'Training labels')
    require(set(TOOLS[:6])<=set(tools) and set(TOOLS[6:]).isdisjoint(tools),'New tool classification')
    fresh=read(PRIVATE/'fresh.json')
    training_ids={str(i['source_id']) for i,_,_ in cases}
    test_ids={str(i['source']) for i in fresh}
    require(len(training_ids)==131 and len(test_ids)==160 and training_ids.isdisjoint(test_ids),
            'Overlapping or duplicated source IDs')
    grams=set().union(*(shingles(i['excerpt']) for i,_,_ in cases))
    for row in fresh:
        held_out=shingles(row['excerpt'])
        require(held_out and held_out.isdisjoint(grams),'Repeated ten-word sequence')
        grams.update(held_out)
    with np.load(dataset,allow_pickle=False) as data:
        require(np.array_equal(data['y'],labels),'Wrong labels or row order')
        states,logits=data['x'],data['z']
    for i,(_,_,bits) in enumerate(cases[:119]):
        require(bits==struct.pack('!2f',*logits[i]).hex(),'Original logits changed')
    margin=logits[:,0]-logits[:,1]
    rule=np.array([json.loads(explain(item,0.))['rule'] for item,_,_ in cases])
    outcomes=dict(original=margin>0,threshold=margin>.5,rule=rule)
    with np.load(head,allow_pickle=False) as weights:
        for layers,suffix in [((12,24),''),((24,),'24')]:
            x=vector(states,layers)
            w,b=weights['w'+suffix],float(weights['b'+suffix])
            # Check stationarity of both the ridge weights and the unpenalised intercept
            # directly in feature space, without calling the ridge solver.
            residual=x@w+b-labels
            penalty=np.square(x-x.mean(axis=0)).sum()/len(x)
            require(penalty>0 and abs(residual.sum())<1e-9 and
                    np.linalg.norm(x.T@residual+penalty*w)<1e-9,'Ridge optimum check failed')
            scores=cross(x,labels,tools)
            if not suffix:
                outcomes.update(activation=scores>.5,combined=rule|(scores>.65))
            else:
                outcomes['block24']=scores>.5
    for k,a in outcomes.items():
        require(record['exploratory_leave_tool_out'][k]==dict(
            historical=confusion(a[:119],labels[:119]),all=confusion(a,labels)),'Training counts changed')
    print('Verified historical logits, labels, tool split, ridge optimality and exploratory results.')


if __name__=='__main__':
    check()
