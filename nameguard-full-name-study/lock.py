"""Check reference and freeze every dependency used to score this cohort."""
from importlib.metadata import version
import json
import re

from sampling import (HOME, STORE, OUT, SOURCE, ROOT, OLD, PANEL, TOOLS, read, write, sha,
                      require, match_skill, select)
from common import MANIFEST
from evaluate import sources

PLAN = OUT / 'plan.json'
HEAD = OLD / 'local-private/head.npz'
N = 825
ORDER = 810227
LIMIT = 192
DRAWS = 50000
SEED = 810228
WEIGHTS = '5106f133b6ba7d63d9ff573889ffe88aa3ae8289a94081775f5a0071f88b5480'


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), 'Duplicate JSON keys')
    return result


def cohort():
    sampling = read(OUT / 'sampling.json')
    for name in ('cohort', 'packet'):
        require(sha(STORE / (name + '.json')) == sampling[name], 'Changed sample')
    rows = read(STORE / 'cohort.json')
    require(len(rows) == len({r['source'] for r in rows}) == N, 'Repeated or missing CV')
    require([r['case'] for r in rows] == [f'F{i+1:04}' for i in range(N)], 'Order drift')
    require(read(STORE / 'packet.json') == [{k:r[k] for k in ('case','tool','excerpt')}
                                            for r in rows], 'Label packet drift')
    return rows


def votes(rows):
    references = []
    for i in (1, 2, 3):
        reader = json.loads((STORE / f'reader{i}.json').read_text(), object_pairs_hook=unique)
        require(set(reader) == {r['case'] for r in rows}, 'Incomplete reader')
        for r in rows:
            q = reader[r['case']]
            require(type(q) is str and (not q or (q in r['excerpt'] and
                    match_skill(r['tool']).search(q) is not None)), 'Invalid supporting quote')
        references.append([bool(reader[r['case']]) for r in rows])
    return list(zip(*references, strict=True))


def manifest():
    prior = read(OLD / 'results/plan.json')
    require(sources() == prior['files'] and sha(HEAD) == WEIGHTS, 'Base experiment drift')
    require(len(set(PANEL)) == 5 and all(re.fullmatch('[A-Z][a-z]+ [A-Z][a-z]+', x)
                                         for x in PANEL), 'Full-name format')
    deps = [OLD / 'recovery_service.py', OLD / 'results/plan.json', OLD / 'results/development.json',
            *(HOME / f for f in ('sampling.py','lock.py','run_large.py','language.py',
                                 'PROTOCOL.md','results/sampling.json'))]
    return dict(files={**sources(), **{str(p.relative_to(ROOT)):sha(p) for p in deps}},
                sample=read(OUT / 'sampling.json'), cases=N, panel=list(PANEL), order=ORDER,
                primary='activation_only', layers=[12,24], cutoff=0.5, reference='AI_majority',
                reader_hashes=[sha(STORE / f'reader{i}.json') for i in (1,2,3)],
                head=WEIGHTS, parameters=read(MANIFEST)['parameter_digest'], limit=LIMIT,
                bootstrap=dict(draws=DRAWS, seed=SEED, unit='CV', paired=True),
                versions={p:version(p) for p in ('mlx','mlx-lm','numpy','transformers')})


def validate():
    plan = read(PLAN)
    require(plan == manifest(), 'Frozen plan mismatch')
    return plan


if __name__ == '__main__':
    rows = cohort()
    data, flow = select()
    require(rows == data and flow == read(OUT / 'sampling.json')['flow'], 'Sampling drift')
    require(len(votes(rows)) == N, 'Missing votes')
    write(PLAN, manifest())
    print('Frozen without inspecting model outcomes', sha(PLAN))
