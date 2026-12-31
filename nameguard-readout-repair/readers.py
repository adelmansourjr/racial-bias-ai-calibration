"""The test votes are not loaded by training or inference."""
import numpy as np
import json
from shared import (require, match_skill, previous, DEV_N, TEST_N, read,
                    STORE, OUT, TOOLS, sha)


def cohort(split):
    require(split in ('dev','test'),'Unknown split')
    sample=read(OUT/'sample.json')
    f=STORE/(split+'.json')
    p=STORE/(split+'-packet.json')
    require(sha(f)==sample[split] and sha(p)==sample[split+'_packet'],'Bad record hash')
    rows=read(f)
    require([r['case'] for r in rows]==[f'{split[0].upper()}{i+1:04}' for i in range(
        DEV_N if split=='dev' else TEST_N)], 'Bad order')
    require(len({r['source'] for r in rows})==len(rows),'Repeated CV')
    require(read(p)==[{k:r[k] for k in ('case','tool','excerpt')} for r in rows], 'Packet drift')
    require({t:sum(r['tool']==t for r in rows) for t in TOOLS}==sample['quota'],'Quota drift')
    return rows


def paths(split):
    return [STORE/f'{split}-reader{i}.json' for i in (1,2,3)]


def votes(split):
    rows=cohort(split)
    refs=[]
    for path in paths(split):
        answers=json.loads(path.read_text(),object_pairs_hook=previous.unique)
        require(set(answers)=={r['case'] for r in rows}, 'Incomplete reader')
        for r in rows:
            q=answers[r['case']]
            require(type(q) is str and (q=='' or q==r['excerpt'] and
                    match_skill(r['tool']).search(q) is not None),'Quote mismatch')
        refs.append([bool(answers[r['case']]) for r in rows])
    return np.asarray(refs).T
