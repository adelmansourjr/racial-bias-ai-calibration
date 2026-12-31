"""Independent external source. No labels and no model outcomes during selection."""
import csv
from collections import Counter, defaultdict
import re
import sys
import unicodedata
from shared import (PANEL, TOOLS, SEED, ROOT, SOURCE, PREV, STORE, OUT, require, sha, digest, norm,
                    snippet, read, write, match_skill, shingles, DEV_N, TEST_N)
from common import WITNESSES,occurrences

URL='https://huggingface.co/datasets/lang-uk/recruitment-dataset-candidate-profiles-english'
PARQUET=STORE/'profiles.parquet'
HASH='a7b1378e0b231507c377659bf2c80fa4ba60c4e31e1107b13425d103879ecc3b'
COMBINED=re.compile(r'(?<![\w-])('+'|'.join(TOOLS)+r')(?![\w-])',re.I)
INDEX={t.lower():t for t in TOOLS}
CONTACT=re.compile(r'(?:[0-9][.() -]*){8}|@|https?[:/.]|www\.|<\||\b[\w.-]+\.(?:com|ua|net|me|org|io|co|dev|uk)\b|(?:BEGIN|END) CV EXCERPT',re.I)


def pool():
    sys.path.append(str(ROOT/'nameguard-peer-review/local-private/data-tools'))
    import pyarrow.parquet as pq
    require(sha(PARQUET)==HASH,'Data drift')
    rows=defaultdict(list)
    seen=set()
    for batch in pq.ParquetFile(PARQUET).iter_batches(columns=['id','CV','CV_lang']):
        for rec in batch.to_pylist():
            k=rec['id']
            require(k and k not in seen,'Duplicate profile')
            seen.add(k)
            if rec['CV_lang']!='en' or not rec['CV']:
                continue
            v=' '.join(unicodedata.normalize('NFC',rec['CV']).split())
            for m in COMBINED.finditer(v):
                t=INDEX.get(m.group().lower())
                if t is None:
                    continue
                excerpt=snippet(v,*m.span())
                if (len(excerpt)<=140 or CONTACT.search(excerpt) or
                    any(unicodedata.category(c) in ('Cc','Cf','Cs') for c in excerpt)):
                    continue
                rank=digest(f'mention:{SEED}:{k}:{m.start()}:{t}')
                rows[k].append((rank,t,excerpt,norm(v)[:100]))
    require(len(seen)==210250,'Source count drift')
    return rows


# Preserve an Excel stress stratum and ensure every tool has substantial representation.
QUOTA=dict(zip(TOOLS,[300,140,60,100,30,100,60,60,80,70],strict=True))


def select():
    require(sha(SOURCE)==read(PREV/'results/sampling.json')['source_hash'],'Earlier source drift')
    require(sum(QUOTA.values())==DEV_N==TEST_N==1000,'Bad allocation')
    rows=pool()
    grams=set()
    prefixes=set()
    with SOURCE.open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            text=unicodedata.normalize('NFC',row['Resume_str'])
            prefixes.add(norm(text)[:100])
            grams.update(shingles(text))
    candidates=defaultdict(list)
    for k,options in rows.items():
        for _,t,text,prefix in sorted(options):
            candidates[t].append((digest(f'order:{SEED}:{t}:{k}'),k,text,prefix))
    taken=set()
    arms={'dev':[], 'test':[]}
    for t in sorted(TOOLS,key=lambda t:len(candidates[t])/QUOTA[t]):
        sample=[]
        for rank,k,text,prefix in sorted(candidates[t]):
            if k in taken or prefix in prefixes:
                continue
            keys=shingles(text)
            if (not keys or not keys.isdisjoint(grams) or
                any(occurrences(text,v) for v in PANEL+tuple(WITNESSES))):
                continue
            require(match_skill(t).search(text),'Target lost')
            prefixes.add(prefix)
            taken.add(k)
            grams.update(keys)
            sample.append(dict(source=k,tool=t,excerpt=text))
            if len(sample)==2*QUOTA[t]:
                break
        require(len(sample)==2*QUOTA[t],f'Insufficient eligible records for {t}')
        sample.sort(key=lambda r:digest(f'split:{SEED}:{r["source"]}'))
        arms['dev'].extend(sample[:QUOTA[t]])
        arms['test'].extend(sample[QUOTA[t]:])
    for split,data in arms.items():
        data.sort(key=lambda r:digest(f'rows:{SEED}:{r["source"]}'))
        for i,r in enumerate(data):
            r['case']=f'{split[0].upper()}{i+1:04}'
    return arms,len(rows)


if __name__=='__main__':
    arms,options=select()
    report=dict(universe=210250,candidates=options,quota=QUOTA,seed=SEED,
                prior=sha(SOURCE),profiles=HASH,selection=sha(ROOT/"nameguard-readout-repair"/"selection.py"),url=URL)
    for split,data in arms.items():
        f=STORE/(split+'.json')
        write(f,data)
        report[split]=sha(f)
        pkt=STORE/(split+'-packet.json')
        write(pkt,[{k:r[k] for k in ('case','tool','excerpt')} for r in data])
        report[split+'_packet']=sha(pkt)
    write(OUT/'sample.json',report)
    print(report)
