"""Fresh CV selection using fixed order and checked historical exclusions."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
OLD=HOME.parent/'nameguard-accuracy-recovery'
STORE=HOME/'local-private'
OUT=HOME/'results'
sys.path.insert(0,str(OLD))
from select_fresh import *
SEED=715430

def pool():
    seen=set()
    for rel in ARCHIVE:
        historical(read(ROOT/rel),seen)
    prior=OLD/'local-private/fresh.json'
    original=read(OLD/'results/sampling.json')
    require(sha(prior)==original['cohort_hash'] and sha(SOURCE)==original['source_hash'],'Source changed')
    with SOURCE.open(encoding='utf-8',newline='') as f:
        docs={r['ID']:' '.join(r['Resume_str'].split()) for r in csv.DictReader(f)}
    blocked={k for k in docs if k in seen or digest('resume:'+k) in seen}
    recent={str(r['source']) for r in read(prior)}
    require(len(blocked)==469 and len(recent)==160 and recent<=docs.keys() and not blocked&recent,'History changed')
    blocked.update(recent)
    prefixes={norm(docs[k])[:100] for k in blocked}
    overlap=set()
    for k in blocked:
        overlap.update(shingles(docs[k]))
    candidates=collections.defaultdict(list)
    matchers={tool:match_skill(tool) for tool in TOOLS}
    for k,v in docs.items():
        if k in blocked or norm(v)[:100] in prefixes:
            continue
        for tool,pattern in matchers.items():
            for found in pattern.finditer(v):
                s,e=found.span()
                excerpt=snippet(v,s,e)
                if re.search(r'(?:[0-9][.() -]*){8}',excerpt) or len(excerpt)<=140 or any(x in excerpt.casefold() for x in ('<|','@','http','www.')):
                    continue
                if not shingles(excerpt).isdisjoint(overlap):
                    continue
                near=bool(NEARBY.search(v[max(0,s-65):e+65]))
                priority=digest(f'primary:{SEED}:{s}:{k}:{tool}:{near}')
                order=(priority,len(pattern.findall(excerpt)),digest(excerpt))
                candidates[tool,near].append((order,k,excerpt))
    require(len(candidates)==2*len(TOOLS),'Missing cell')
    return docs,candidates,prefixes,overlap

def select():
    docs,candidates,prefixes,overlap=pool()
    chosen=[]
    used=set()
    for (tool,near),options in sorted(candidates.items(),key=lambda it:(len(set(r[1] for r in it[1])),it[0])):
        count=0
        for _,k,text in sorted(options):
            prefix=norm(docs[k])[:100]
            gram=shingles(text)
            if k in used or prefix in prefixes or not gram or not gram.isdisjoint(overlap):
                continue
            used.add(k)
            overlap.update(gram)
            prefixes.add(prefix)
            chosen.append(dict(source=k,tool=tool,near=near,excerpt=text))
            count+=1
            if count==2:
                break
        require(count==2,'Missing sampling cell')
    random.Random(SEED).shuffle(chosen)
    for i,r in enumerate(chosen,1):
        r['case']=f'H{i:02d}'
    return chosen


if __name__=='__main__':
    cohort=select()
    require(len(cohort)==40,'Insufficient records')
    write(STORE/'cohort.json',cohort)
    write(STORE/'packet.json',[{k:r[k] for k in ('case','tool','excerpt')} for r in cohort])
    print('Case set frozen',sha(STORE/'cohort.json'))
