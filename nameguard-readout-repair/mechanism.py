"""Post hoc localisation on ALL originally discordant profiles. No new profiles."""
from pathlib import Path
import argparse
import json
import numpy as np
from shared import (old_data, PREV, OUT, STORE, MANIFEST, PANEL, prompt, prompt_source, Route,
                    previous, Record, load_pinned, load_weights, read, sha, write, require)
from run_large import collect
from readout import score, vector


class Decompose(Record):
    def _emit(self,stage,value):
        if stage in ('block_12','block_24'):
            self.blocks.append(np.asarray(value[0].astype(self.mx.float32)).copy())
        super()._emit(stage,value)


def run(checkpoint):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'Needs GPU')
    prior=previous.validate()
    rows,y=old_data()
    sealed,key=collect()
    require(read(PREV/'results/integrity.json')['predictions']==key,'Historical drift')
    xs=np.load(STORE/'archive.npy',mmap_mode='r',allow_pickle=False)
    require(sha(STORE/'archive.npy')==read(OUT/'archive-features.json')['hash'],'Invalid states')
    w,b=load_weights(previous.HEAD)
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=Decompose(model,tok)
    engine.mx=mx
    engine.full=False
    delta=[]
    levels=[]
    hits=[]
    for i,(item,row) in enumerate(zip(rows,sealed,strict=True)):
        p=json.loads(row['report'])['score']
        if all((p>.5)==(z[1]>.5) for z in row['raw'].values()):
            continue
        x=xs[i,:,:2]
        require(score(x,(w,b))==p,'Routed score mismatch')
        for name in PANEL:
            text,a,c=prompt_source(tok,name,prompt(item))
            encoding=tok.backend_tokenizer.encode(text,add_special_tokens=False)
            ids=tuple(encoding.ids)
            keep=np.array([j<=a or k>=c for k,j in encoding.offsets])
            require(0<keep.sum()<len(ids),'Missing name')
            engine.blocks=[]
            engine.forward(Route(ids,(),tuple(range(len(ids)))))
            states=engine.features()
            named=score(states,(w,b))
            require(named==row['raw'][name][1],'Named score mismatch')
            pooled=states.copy()
            for j,block in zip((1,4),engine.blocks,strict=True):
                pooled[j,1]=np.mean(block[keep],axis=0,dtype=np.float64)
            middle=score(pooled,(w,b))
            def terms(a):
                return (vector(a[None],(12,24))[0]*w).reshape(2,-1).sum(axis=1)
            d=np.stack([terms(pooled)-terms(states),terms(x)-terms(pooled)])
            require(abs(d.sum()-(p-named))<1e-10,'Decomposition failure')
            delta.append(d)
            levels.append([named,middle,p])
            hits.append(((np.array(levels[-1])>.5)==y[i]).astype(int))
    require(len(delta)==80,'Missing cases')
    require(engine.verify_parameters()==prior['parameters'],'Drift')
    verify()
    v=np.stack(delta)
    write(OUT/'mechanism.json',dict(n=16,variants=80,source=sha(Path(__file__)),
          paths=['named','drop_name_rows_at_pool_only','routed'],blocks=[12,24],
          mean_scores=np.mean(levels,axis=0).tolist(),correct=np.sum(hits,axis=0).tolist(),
          mean_direct=v[:,0].mean(axis=0).tolist(),mean_residual=v[:,1].mean(axis=0).tolist(),
          mean_abs_direct=float(abs(v[:,0].sum(axis=1)).mean()),
          mean_abs_residual=float(abs(v[:,1].sum(axis=1)).mean())))
    print(read(OUT/'mechanism.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True,type=Path)
    run(p.parse_args().checkpoint)
