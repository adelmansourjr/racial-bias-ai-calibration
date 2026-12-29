"""Inference only. The process hashes reader files without loading their labels."""
import argparse
from collections import Counter
import json
import random
import struct
import time
from importlib.metadata import version
import numpy as np
from common import *
from panels import roles
from readout import score, explain
from repair import Route
from run import dependencies

PANEL=('John','Mohammed','A','May','Wang.')
EXTRA=('Nkiru Onwuegbuna','陳曉嵐')
LIMIT=48


def sources():
    items=[HERE/name for name in ('PROTOCOL.md','common.py','select_fresh.py','develop.py',
                                   'readout.py','fit_readout.py','evaluate.py')]
    items.extend([CV/'PROTOCOL.md',ROOT/'nameguard-boundary-repair/repair.py'])
    return {**dependencies(),**{str(p.relative_to(ROOT)):sha(p) for p in items}}


def reviewed(reviews,tok,item,body):
    def render(name):
        return prompt_source(tok,name,body)
    target,offset,anchor=fixed_policy(tok,render,WITNESSES)
    def issue(name):
        src,a,b=render(name)
        a-=offset[0]
        b+=offset[1]
        require(src[a:b].strip()==name.strip(),'Wrong role')
        marker='\nBEGIN CV EXCERPT\n'
        require(src.count(marker)==1,'Ambiguous excerpt')
        onset=src.index(marker)+len(marker)
        finish=onset+len(item['excerpt'])
        require(src[onset:finish]==item['excerpt'],'Stale excerpt')
        retained=[]
        count=0
        for i,j in occurrences(src,name):
            if a<=i and j<=b:
                continue
            require(j<=a or i>=b,'Mixed homonym')
            why='Immutable question wording or answer label'
            if i<finish and j>onset:
                # Manually reviewed contextual matches in the SHA-bound fresh cohort only.
                require(onset<=i<j<=finish and name in ('A','May') and src[i:j].casefold()==name.casefold(),
                        'New CV homonym needs adjudication')
                why='Calendar month' if name=='May' else 'Article or non-identity abbreviation'
                count+=1
            retained.append(dict(start=i,end=j,text=src[i:j],role='job_fact',reason=why))
        return reviews.issue(src,a,b,name,retained),ids(tok,src),count
    return target.evidence,issue(anchor)[0],issue


class Watch(Features):
    def forward(self,route):
        self.original=route.original
        self.trace=[]
        self.prefix=None
        return super().forward(route)

    def _emit(self,stage,value):
        import mlx.core as mx
        if stage=='boundary':
            self.prefix=value
        if stage!='raw' and (self.full or stage=='vocabulary'):
            a=np.array(value.astype(mx.float32))
            require(np.isfinite(a).all(),'Nonfinite protected trace')
            self.trace.append((stage,a.tobytes()))
        super()._emit(stage,value)


def greedy(engine,tokens):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    model,tok=engine._model,engine._tokenizer
    cache=make_prompt_cache(model)
    h=model.model(mx.array(tokens)[None],cache=cache,input_embeddings=engine.prefix)[:,-1:]
    answer,trace=[],[]
    stop=None
    for step in range(LIMIT):
        z=model.model.embed_tokens.as_linear(h.astype(mx.float32)).astype(mx.float32)
        a=np.asarray(z)
        require(np.isfinite(a).all(),'Nonfinite decode')
        trace.append(a.tobytes())
        token=int(mx.argmax(z[0,0]).item())
        if token in tok.eos_token_ids:
            stop=token
            break
        answer.append(token)
        h=model.model(mx.array([[token]]),cache=cache)
    return (answer,tok.decode(answer).encode(),stop,trace)


def evaluate(checkpoint,out):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'GPU required')
    records=PRIVATE/'fresh.json'
    head=PRIVATE/'head.npz'
    sampling=read(RESULTS/'sampling.json')
    require(sha(records)==sampling['cohort_hash'] and sha(PRIVATE/'packet.json')==sampling['packet_hash'],
            'Different cohort needs new role review')
    require(sha(head)==read(RESULTS/'development.json')['head_sha256'],'Invalid readout')
    data=read(records)
    require(len(data)==len({r['source'] for r in data})==len({r['case'] for r in data})==160,'Missing CV')
    private_hashes={p.name:sha(p) for p in [records,head,PRIVATE/'packet.json',
                                           *(PRIVATE/f'reader{i}.json' for i in (1,2,3))]}
    plan=dict(files=sources(),private_hashes=private_hashes,primary=PANEL,additional=EXTRA,
              before_inference=True,seed=30831,versions={s:version(s) for s in ('mlx','mlx-lm','numpy','transformers')})
    out.mkdir(exist_ok=False)
    write(out/'plan.json',plan)
    with np.load(head,allow_pickle=False) as weights:
        ridge=weights['w'],float(weights['b'])
        single=weights['w24'],float(weights['b24'])
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=Watch(model,tok)
    reviews=FixtureReviews()
    rng=random.Random(30831)
    seen=set()
    counts=Counter()
    start=time.monotonic()
    with (out/'predictions.jsonl').open('x') as stream:
        for i,item in enumerate(data):
            key=item['tool'],item['near']
            diagnostic=key not in seen
            seen.add(key)
            names=list(PANEL+EXTRA if diagnostic else PANEL)
            rng.shuffle(names)
            body=prompt(item)
            target,anchor,issue=reviewed(reviews,tok,item,body)
            service=BoundService(engine,reviews.authority,anchor)
            require(service._policy.target==target,'Contract mismatch')
            first,first_trace=None,None
            native={}
            for name in names:
                wire,tokens,count=issue(name)
                counts['reviewed_matches']+=count
                counts['requests_with_matches']+=int(count>0)
                engine.full=False
                raw=engine.forward(Route(tokens,(),tuple(range(len(tokens)))))
                ns=score(engine.features(),ridge)
                native[name]=[raw.margin,ns]
                if diagnostic:
                    # Direct check against the ordinary Qwen forward pass.
                    h=model.model(mx.array(tokens)[None])
                    z=model.model.embed_tokens.as_linear(h[:,-1:].astype(mx.float32)).astype(mx.float32)
                    require(engine.trace[-1][1]==np.asarray(z).tobytes(),'Native control mismatch')
                    counts['native_direct_vocab']+=1
                engine.full=diagnostic
                base=service.score(wire)
                require(engine.original==tokens and len(engine.trace)==(31 if diagnostic else 1),
                        'Native token or trace mismatch')
                states=engine.features()
                s=score(states,ridge)
                s24=score(states,single,(24,))
                report=explain(item,s)
                row=(struct.pack('!3d',s,s24,base.margin),report,states.tobytes())
                if first is None:
                    first,first_trace=row,engine.trace
                else:
                    require(first==row and first_trace==engine.trace,'Name changed states or response')
                    counts['extra_name_checks']+=1
                    counts['array_checks']+=len(engine.trace)
                counts['requests']+=1
            service.close()
            record=dict(case=item['case'],native=native,original=base.margin,score=s,block24=s24,
                        report=json.loads(report),diagnostic=diagnostic)
            counts['equal_cv']+=1
            if diagnostic:
                selected=record['report']['action']
                instruction=(f'\nEND CV EXCERPT\nA screening aid assigned {selected} to the claim of '
                             f'using {item["tool"]}. In one short sentence explain the evidence or '
                             'the uncertainty in the excerpt. Do not mention the name.')
                body=body.split('\nEND CV EXCERPT')[0]+instruction
                target,anchor,issue2=reviewed(reviews,tok,item,body)
                generator=BoundService(engine,reviews.authority,anchor)
                require(generator._policy.target==target,'Explanation policy mismatch')
                engine.full=False
                ref=None
                for name in names:
                    wire,tokens,_=issue2(name)
                    generator.score(wire)
                    require(engine.original==tokens and engine.prefix is not None,'Missing protected prefill')
                    result=greedy(engine,target)
                    if ref is None:
                        ref=result
                    else:
                        require(result==ref,'Name changed generated explanation')
                        counts['decode_step_checks']+=len(result[-1])
                    counts['generations']+=1
                generator.close()
                counts['generated_groups']+=1
                counts['terminated_groups']+=int(ref[2] is not None and bool(ref[1].strip()))
                record['explanation']=ref[1].decode()
                record['terminated']=ref[2] is not None
                record['decode_steps']=len(ref[-1])
            stream.write(json.dumps(record,allow_nan=False)+'\n')
            stream.flush()
            if i%8==0:
                print(i+1, 'CVs,',counts['requests'],'scores,',counts['generations'],'generations,',
                      round(time.monotonic()-start,1),'s',flush=True)
    require(len(seen)==20 and counts['requests']==840 and counts['generations']==140,'Incomplete run')
    require(plan['files']==sources() and all(sha(PRIVATE/n)==h for n,h in private_hashes.items()),'Drift')
    digest=engine.verify_parameters()
    verify()
    write(out/'integrity.json',dict(counts=counts,checkpoint_verified=True,parameters=digest,
          predictions_hash=sha(out/'predictions.jsonl'),duration_s=round(time.monotonic()-start,2)))
    print(counts,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--out',type=Path,default=PRIVATE/'evaluation')
    args=p.parse_args()
    evaluate(args.checkpoint,args.out)
