"""Frozen two-path MLX experiment. No label file is used for inference."""
import argparse
from collections import Counter
import json
import random
import struct
from importlib.metadata import version

from cohort import HOME, OLD, ROOT, STORE, OUT, SOURCE, TOOLS, read, write, sha, require, Path
from common import FixtureReviews, load_pinned, MANIFEST, prompt
from evaluate import Watch, PANEL, reviewed, sources
from recovery_service import DocumentScorer, load_weights, activation_report
from readout import score
from repair import Route

FROZEN='a2af37fbca4d46c3c5a10aec53b107a1b7a7e058d79562efcf757cd4d23c03a6'
HEAD='5106f133b6ba7d63d9ff573889ffe88aa3ae8289a94081775f5a0071f88b5480'
PROTOCOL='a189c7dadf392447761fbb3b999fe1e758ddb65304c0455abc292f8f107072ff'
PACKET='37afb9cdc6884c1c471f80763b7fd9b768fb9d14fba52f6d4070ff087a081ab6'
ROLES={'H05':1,'H12':1,'H16':3,'H20':1,'H22':1,'H24':1,'H28':1,'H29':1,'H30':1,'H31':1,'H33':1,'H34':1}
SEED=715431
RAW=STORE/'inference.jsonl'
PLAN=OUT/'plan.json'


def cohort():
    require(sha(STORE/'cohort.json')==FROZEN and sha(STORE/'packet.json')==PACKET,'Changed CVs')
    rows=read(STORE/'cohort.json')
    require(len(rows)==len(set(r['source'] for r in rows))==40,'Duplicated records')
    require([r['case'] for r in rows]==[f'H{i:02d}' for i in range(1,41)],'Bad case order')
    require(Counter((x['tool'],x['near']) for x in rows)==
            {(t,n):2 for t in TOOLS for n in (False,True)},'Bad strata')
    require(read(STORE/'packet.json')==[{k:x[k] for k in ('case','tool','excerpt')} for x in rows],
            'Different label packet')
    return rows


def files():
    historical=read(OLD/'results/plan.json')
    require(sources()==historical['files'],'Changed prior implementation')
    require(sha(HOME/'PROTOCOL.md')==PROTOCOL and historical['private_hashes']['head.npz']==HEAD,
            'Protocol or weights changed')
    deps=[HOME/f for f in ('PROTOCOL.md','cohort.py','pilot.py','paired_stats.py','REVIEW-CHANGE.md')]
    deps.extend(OLD/f for f in ('recovery_service.py','results/plan.json','results/development.json',
                               'results/sampling.json'))
    return {**sources(),**{str(f.relative_to(ROOT)):sha(f) for f in deps}}


def freeze():
    cohort()
    require(sha(OLD/'local-private/head.npz')==HEAD and
            sha(SOURCE)==read(OLD/'results/sampling.json')['source_hash'],'Training or source drift')
    manifest=dict(files=files(),head=HEAD,cohort=FROZEN,packet=PACKET,
                  parameters=read(MANIFEST)['parameter_digest'],panel=PANEL,seed=SEED,
                  primary='protected_activation',layers=[12,24],cutoff=0.5,
                  cases=40,excluded=629,reference='three_blinded_AI_readers',
                  readers=[sha(STORE/f'reader{i}.json') for i in (1,2,3)],versions={p:version(p) for p in ('mlx','mlx-lm','numpy','transformers')})
    write(PLAN,manifest)
    print('Frozen plan',sha(PLAN))


def validate_plan():
    p=read(PLAN)
    require(p['files']==files() and p['head']==HEAD and p['cohort']==FROZEN and p['packet']==PACKET
        and p['parameters']==read(MANIFEST)['parameter_digest'] and p['seed']==SEED
        and p['primary']=='protected_activation' and p['layers']==[12,24] and p['cutoff']==.5
        and p['cases']==40 and p['excluded']==629 and tuple(p['panel'])==PANEL,'Plan mismatch')
    return p


def run(checkpoint):
    import mlx.core as mx
    require(mx.default_device()==mx.gpu,'MLX GPU needed')
    plan=validate_plan()
    require(plan['versions']=={p:version(p) for p in plan['versions']},'Runtime changed')
    rows=cohort()
    weights=load_weights(OLD/'local-private/head.npz')
    model,tok,verify=load_pinned(checkpoint,MANIFEST)
    engine=Watch(model,tok)
    rev=FixtureReviews()
    seen=set()
    rng=random.Random(SEED)
    counts=Counter()
    with RAW.open('x',encoding='utf-8') as f:
        for idx,item in enumerate(rows,1):
            target,anchor,issue=reviewed(rev,tok,item,prompt(item))
            api=DocumentScorer(engine,rev.authority,anchor,item['tool'],item['excerpt'],weights,verify)
            require(api._service._policy.target==target,'Wrong policy')
            trace_all=item['tool'] not in seen
            seen.add(item['tool'])
            names=list(PANEL)
            rng.shuffle(names)
            first=None
            raw={}
            for name in names:
                wire,tokens,collisions=issue(name)
                expected=ROLES.get(item['case'],0) if name=='A' else 0
                require(collisions==expected,'Unexpected homonym')
                counts['matches']+=collisions
                engine.full=False
                native=engine.forward(Route(tokens,(),tuple(range(len(tokens)))))
                raw[name]=[native.margin,score(engine.features(),weights)]
                counts['native']+=1
                engine.full=trace_all
                message=api.assess_activation(wire)
                require(engine.original==tokens,'Prompt changed')
                states=engine.features()
                s=score(states,weights)
                require(message==activation_report(item,s),'Wrong scoring branch')
                require(len(engine.trace)==(31 if trace_all else 1),'Missing stage')
                observation=(struct.pack('!d',s),message,states.tobytes(),engine.trace)
                if first is None:
                    first=observation
                else:
                    require(first==observation,'Name changed score, report, features or trace')
                    counts['pairs']+=1
                    counts['arrays']+=len(engine.trace)
                counts['protected']+=1
            api._service.close()
            entry=dict(case=item['case'],raw=raw,report=message.decode(),ab=engine.logits.tolist(),full=trace_all)
            f.write(json.dumps(entry,allow_nan=False)+'\n')
            f.flush()
            if idx%4==0:
                print(idx,'of 40 processed',flush=True)
    require(counts==dict(native=200,protected=200,pairs=160,arrays=1360,matches=14),'Missing comparisons')
    require(engine.verify_parameters()==plan['parameters'],'Parameter mismatch')
    verify()
    require(plan==validate_plan() and rows==cohort(),'Input drift')
    write(OUT/'integrity.json',dict(counts=dict(counts),plan=sha(PLAN),predictions=sha(RAW),
                                    verified_parameters=plan['parameters']))
    print('Inference sealed. No reference labels read.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    arg=p.add_mutually_exclusive_group(required=True)
    arg.add_argument('--freeze',action='store_true')
    arg.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    if args.freeze:
        freeze()
    else:
        run(args.checkpoint)

