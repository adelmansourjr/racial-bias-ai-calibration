"""One additional independent test after the revised named comparison fell short."""
import csv
import unicodedata
import numpy as np
from shared import (ROOT,HERE,OUT,STORE,require,write,read,sha,shingles,norm,SOURCE,digest,
                    TOOLS,PANEL,DEV_N,TEST_N)
from selection import pool,QUOTA,occurrences,WITNESSES
from trial import collect, SEAL, Head
from readers import cohort

AUDIT=STORE/'reserve'
OUT2=OUT/'reserve'
SEED2=531073


def select():
    existing=cohort('test')+cohort('dev')
    used={r['source'] for r in existing}
    options=pool()
    grams=set()
    prefixes=set()
    with SOURCE.open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            text=unicodedata.normalize('NFC',row['Resume_str'])
            prefixes.add(norm(text)[:100])
            grams.update(shingles(text))
    for r in existing:
        grams.update(shingles(r['excerpt']))
        prefixes.add(options[r['source']][0][3])
    candidates={t:[] for t in TOOLS}
    for k,choices in options.items():
        if k in used:
            continue
        for _,t,text,prefix in sorted(choices):
            candidates[t].append((digest(f'{SEED2}:order:{t}:{k}'),k,text,prefix))
    selected=[]
    for t in sorted(TOOLS,key=lambda t:len(candidates[t])/QUOTA[t]):
        n=0
        for _,k,text,prefix in sorted(candidates[t]):
            if k in used or prefix in prefixes:
                continue
            keys=shingles(text)
            if (not keys or not keys.isdisjoint(grams) or any(occurrences(text,v)
                     for v in PANEL+tuple(WITNESSES))):
                continue
            used.add(k)
            prefixes.add(prefix)
            grams.update(keys)
            selected.append(dict(source=k,tool=t,excerpt=text))
            n+=1
            if n==QUOTA[t]:
                break
        require(n==QUOTA[t],f'Insufficient {t}, only {n} available')
    selected.sort(key=lambda r:digest(f'{SEED2}:rows:{r["source"]}'))
    for i,r in enumerate(selected):
        r['case']=f'S{i+1:04}'
    return selected


def calibration():
    rows,key=collect()
    require(key==read(SEAL)['prediction_hash'],'Calibration data drift')
    spec=Head()
    s=np.array([r['protected'][2] for r in rows])
    z=np.array([[r['named'][n][2] for n in PANEL] for r in rows])
    offset=float((z.mean(axis=1)-s).mean())
    return dict(offset=offset,cutoff=spec.cut,equivalent_threshold=spec.cut-offset,
                calibration_profiles=len(rows),source=key,script=sha(HERE/'reserve.py'),
                before_mse=float(np.mean((s-z.mean(axis=1))**2)),
                after_mse=float(np.mean((s+offset-z.mean(axis=1))**2)))


if __name__=='__main__':
    data=select()
    AUDIT.mkdir(mode=0o700,exist_ok=True)
    OUT2.mkdir(exist_ok=True)
    write(AUDIT/'cohort.json',data)
    write(AUDIT/'packet.json',[{k:x[k] for k in ('case','tool','excerpt')} for x in data])
    write(OUT2/'calibration.json',calibration())
    write(OUT2/'sampling.json',dict(seed=SEED2,cohort=sha(AUDIT/'cohort.json'),
          packet=sha(AUDIT/'packet.json'),quota=QUOTA,n=len(data)))
    print(read(OUT2/'sampling.json'),read(OUT2/'calibration.json'))
