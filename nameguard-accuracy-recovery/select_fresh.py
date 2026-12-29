"""No inference or labels in the sampling step."""
import csv
import collections
import re
import random
from common import ROOT, PRIVATE, RESULTS, read, write, sha, require
from sample import NEARBY, match_skill, norm, snippet, PRIOR, sha as digest

TOOLS=('Excel','SQL','AutoCAD','SAP','QuickBooks','Photoshop',
       'Illustrator','SharePoint','Oracle','PowerPoint')
ARCHIVE=PRIOR+(
    'research/experiment/cases.json','internal-name-erasure/resources/cases.json',
    'name-blind-hiring/resources/cases.json','qwen-safe-runtime/resources/cases.json',
    'qwen-safe-runtime/expanded_identity_v2/resources/fresh-cases.json',
    'qwen-safe-runtime/proxy_firewall/resources/cases.json',
    'qwen-internal-invariance/resources/cases.json','qwen-internal-invariance/resources/utility-cases.json',
    'name-invariance-research/data/real-review-queue.json',
    'name-invariance-hardening/audit/real-source-freeze.json','name-alias-hardening/audit/real-aliases-freeze.json',
    'nameguard-real-evidence/local-private/cohort.json',
    'nameguard-real-evidence/local-private/fresh-cohort.json',
    'nameguard-real-evidence/local-private/confirm-cohort.json',
    'research/experiment/ranking/pool-manifest.json',
    'research/experiment/ranking_secondary_full_pools/pool-manifest.json')
SOURCE=ROOT/'research/data/Resume.csv'


def historical(node, values):
    if isinstance(node,dict):
        for k,v in node.items():
            if k in ('source_id','source_cv_id','resume_id','cv','cv_cluster') and type(v) in (str,int):
                values.add(str(v))
            historical(v,values)
    elif isinstance(node,list):
        for v in node:
            historical(v,values)


def shingles(s):
    words=re.findall(r'\w+',s.casefold())
    return {' '.join(words[i:i+10]) for i in range(len(words)-9)}


def choose():
    seen=set()
    for rel in ARCHIVE:
        historical(read(ROOT/rel),seen)
    with SOURCE.open(encoding='utf-8',newline='') as f:
        docs={r['ID']:' '.join(r['Resume_str'].split()) for r in csv.DictReader(f)}
    blocked={k for k in docs if k in seen or digest('resume:'+k) in seen}
    print('excluded',len(blocked))
    require(len(blocked)>=469,'Incomplete prior-exposure index')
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
                if len(excerpt)<=140 or any(x in excerpt.casefold() for x in ('<|','@','http','www.')):
                    continue
                if not shingles(excerpt).isdisjoint(overlap):
                    continue
                near=bool(NEARBY.search(v[max(0,s-65):e+65]))
                priority=digest(f'recovery:301226:{k}:{tool}:{near}')
                order=(priority,len(pattern.findall(excerpt)),digest(excerpt))
                candidates[tool,near].append((order,k,excerpt))
    require(len(candidates)==2*len(TOOLS),'Missing cell')
    chosen=[]
    used=set()
    for (tool,near),rows in sorted(candidates.items(),key=lambda it:len(set(r[1] for r in it[1]))):
        n=0
        for _,k,excerpt in sorted(rows):
            prefix=norm(docs[k])[:100]
            gram=shingles(excerpt)
            if k in used or prefix in prefixes or not gram.isdisjoint(overlap):
                continue
            chosen.append(dict(source=k,tool=tool,near=near,excerpt=excerpt))
            used.add(k)
            prefixes.add(prefix)
            overlap.update(gram)
            n+=1
            if n==8: break
        print(tool,near,n)
        require(n==8,'Insufficient unused documents')
    random.Random(301226).shuffle(chosen)
    for i,row in enumerate(chosen):
        row['case']=f'R{i:03d}'
    return chosen, len(blocked)


if __name__=='__main__':
    cohort,blocked=choose()
    path=PRIVATE/'fresh.json'
    write(path,cohort)
    write(PRIVATE/'packet.json',[{k:r[k] for k in ('case','tool','excerpt')} for r in cohort])
    write(RESULTS/'sampling.json',dict(documents=len(cohort),tools=TOOLS,per_cell=8,
        excluded=blocked,source_hash=sha(SOURCE),cohort_hash=sha(path),packet_hash=sha(PRIVATE/'packet.json'),
        script_hash=sha(ROOT/'nameguard-accuracy-recovery/select_fresh.py')))
