"""Development data only. Read historical CVs and extract fixed Qwen features."""
from common import *
import argparse
import numpy as np
import struct


def main(checkpoint,out):
    require(not out.exists(),'Choose a new file')
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'GPU required')
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=Features(model,tok)
    reviews=FixtureReviews()
    states,logits,labels=[],[],[]
    for i,(item,y,historical) in enumerate(training()):
        service,issue=setup(engine,reviews,item)
        service.score(issue('Tomas Vale')[0])
        if historical:
            require(historical==struct.pack('!2f',*engine.logits).hex(),'Archived logits changed')
        states.append(engine.features())
        logits.append(engine.logits)
        labels.append(y)
        service.close()
        if i%20==0:print(i,flush=True)
    engine.verify_parameters()
    verify()
    require(len(states)==131,'Unexpected cohort')
    with out.open('xb') as f:
        np.savez(f,x=states,z=logits,y=labels)
    print('Historical 119/119 protected logits reproduced. Saved 131 development cases.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,default=PRIVATE/'train.npz')
    args=p.parse_args()
    main(args.checkpoint,args.out)
