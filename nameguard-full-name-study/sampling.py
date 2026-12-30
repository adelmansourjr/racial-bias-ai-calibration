"""Freeze one mention per eligible, previously unused CV, without scores or labels."""
from pathlib import Path
import collections
import csv
import re
import sys

HOME = Path(__file__).resolve().parent
OLD = HOME.parent / 'nameguard-accuracy-recovery'
PILOT = HOME.parent / 'nameguard-activation-primary'
STORE, OUT = HOME / 'local-private', HOME / 'results'
sys.path.insert(0, str(OLD))
from select_fresh import (ARCHIVE, NEARBY, ROOT, SOURCE, TOOLS, digest, historical,
                          match_skill, norm, read, require, sha, shingles, snippet, write)

PANEL = ('John Carter', 'Mohammed Rahman', 'Priya Kumar', 'Mei Chen', 'Amina Okafor')
SEED = 810226


def select():
    older = set()
    for rel in ARCHIVE:
        historical(read(ROOT / rel), older)
    previous = OLD / 'local-private/fresh.json'
    pilot = PILOT / 'local-private/cohort.json'
    sampling = read(OLD / 'results/sampling.json')
    require(sha(previous) == sampling['cohort_hash'] and
            sha(pilot) == read(PILOT / 'results/plan.json')['cohort'] and
            sha(SOURCE) == sampling['source_hash'], 'History changed')
    with SOURCE.open(encoding='utf-8', newline='') as f:
        docs = {r['ID']: ' '.join(r['Resume_str'].split()) for r in csv.DictReader(f)}
    blocked = {k for k in docs if k in older or digest('resume:' + k) in older}
    require(len(blocked) == 469, 'Historical exclusions changed')
    for path, n in [(previous, 160), (pilot, 40)]:
        more = {str(r['source']) for r in read(path)}
        require(len(more) == n and more <= docs.keys() and not blocked & more, 'Record collision')
        blocked.update(more)
    prefixes = {norm(docs[k])[:100] for k in blocked}
    grams = set()
    for k in blocked:
        grams.update(shingles(docs[k]))
    patterns = {t: match_skill(t) for t in TOOLS}
    stats = collections.Counter(source=len(docs), history=len(blocked))
    cohort = []
    for k in sorted(docs.keys() - blocked, key=lambda i: digest(f'order:{SEED}:{i}')):
        v = docs[k]
        prefix = norm(v)[:100]
        if prefix in prefixes:
            stats['prefix_overlap'] += 1
            continue
        choices = []
        for tool, pattern in patterns.items():
            for found in pattern.finditer(v):
                s, e = found.span()
                text = snippet(v, s, e)
                choices.append((digest(f'mention:{SEED}:{k}:{tool}:{s}'), tool, s, e, text))
        if not choices:
            stats['no_mention'] += 1
            continue
        for _, tool, s, e, text in sorted(choices):
            if (len(text) <= 140 or re.search(r'(?:[0-9][.() -]*){8}', text)
                    or any(x in text.casefold() for x in ('<|', '@', 'http', 'www.'))
                    or any(x.casefold() in text.casefold() for x in PANEL)):
                continue
            keys = shingles(text)
            if not keys or not keys.isdisjoint(grams):
                continue
            prefixes.add(prefix)
            grams.update(keys)
            cohort.append(dict(case=f'F{len(cohort)+1:04}', source=k, tool=tool, excerpt=text,
                               near=bool(NEARBY.search(v[max(0, s-65):e+65]))))
            break
        else:
            stats['no_safe_unique_excerpt'] += 1
    stats['included'] = len(cohort)
    require(sum(stats.values()) == 2 * len(docs), 'Sample flow')
    require({r['tool'] for r in cohort} == set(TOOLS), 'Missing tool')
    return cohort, dict(stats)


def freeze():
    rows, flow = select()
    packet = [{k: r[k] for k in ('case', 'tool', 'excerpt')} for r in rows]
    write(STORE / 'cohort.json', rows)
    write(STORE / 'packet.json', packet)
    write(OUT / 'sampling.json', dict(flow=flow, source_hash=sha(SOURCE), seed=SEED,
                                      cohort=sha(STORE / 'cohort.json'), packet=sha(STORE / 'packet.json'),
                                      tools=dict(collections.Counter(r['tool'] for r in rows)),
                                      near=sum(r['near'] for r in rows)))
    print(read(OUT / 'sampling.json'))


if __name__ == '__main__':
    freeze()
