"""No outcome comparisons or reference parsing. Each request gets a fresh forward."""
import argparse
from collections import Counter
from pathlib import Path
import json
import os
import random
import struct
import time
import numpy as np

from lock import (STORE, OUT, PLAN, HEAD, N, ORDER, LIMIT, PANEL, TOOLS, MANIFEST, cohort, validate,
                  read, sha, require, write, unique)
from common import FixtureReviews, load_pinned, prompt, prompt_source, LAYERS
from evaluate import Watch, reviewed
from recovery_service import DocumentScorer, load_weights, activation_report
from readout import score
from repair import Route
from language import canary, explain

RAW = STORE / 'sealed'
SEAL = OUT / 'integrity.json'


class Record(Watch):
    """Keep the frozen forward. Defer copies until vocabulary for the seven summaries."""
    def _emit(self, stage, value):
        import mlx.core as mx
        if self.full:
            return super()._emit(stage, value)
        if stage in [f'block_{i}' for i in LAYERS] or stage == 'final_hidden':
            v = value[0].astype(mx.float32)
            self.summary.append(mx.stack([v[-1], mx.mean(v, axis=0)]))
        if stage == 'vocabulary':
            features = mx.stack(self.summary)
            mx.eval(features, value)
            self.summary = list(np.asarray(features).copy())
            a = np.asarray(value)
            require(np.isfinite(a).all(), 'Nonfinite trace')
            self.logits = a[0,0,self._labels].copy()
            self.trace.append((stage, a.tobytes()))


def assess(engine, reviews, item, weights, verify, names, full):
    tok = engine._tokenizer
    body = prompt(item)
    target, anchor, issue = reviewed(reviews, tok, item, body)
    api = DocumentScorer(engine, reviews.authority, anchor, item['tool'], item['excerpt'], weights, verify)
    require(api._service._policy.target == target, 'Unexpected policy')
    raw, originals, frames = {}, set(), set()
    first = None
    for name in names:
        text, a, b = prompt_source(tok, name, body)
        require(text[a:b] == name, 'Unexpected name span')
        frames.add((text[:a], text[b:]))
        wire, tokens, collisions = issue(name)
        require(not collisions, 'Homonym needs review')
        originals.add(tokens)
        engine.full = False
        native = engine.forward(Route(tokens, (), tuple(range(len(tokens)))))
        raw[name] = [native.margin, score(engine.features(), weights)]
        engine.full = full
        message = api.assess_activation(wire)
        require(engine.original == tokens, 'Prompt changed')
        states = engine.features()
        s = score(states, weights)
        require(message == activation_report(item,s), 'Wrong head or report')
        require(len(engine.trace) == (31 if full else 1), 'Missing trace')
        observation = (struct.pack('!d',s), message, states.tobytes(), engine.trace)
        if first is None:
            first = observation
        else:
            require(observation == first, 'Name changed protected score, report, features or logits')
    api._service.close()
    require(len(originals) == len(raw) == 5 and len(frames) == 1, 'Bad counterfactual pair')
    return dict(raw=raw, report=message.decode(), ab=engine.logits.tolist(), full=full)


def read_row(path, case, full, plan_hash):
    row = json.loads(path.read_text(), object_pairs_hook=unique)
    require(row['plan'] == plan_hash and row['case'] == case and row['full'] is full
            and set(row['raw']) == set(PANEL), 'Stale checkpoint')
    text = row['text']
    require(1 <= text['steps'] <= LIMIT and len(text['digest']) == 64 and
            (text['stop'] is not None or text['steps'] == LIMIT), 'Incomplete checkpoint')
    return row


def collect():
    import hashlib
    rows = cohort()
    plan_hash = sha(PLAN)
    seen, entries = set(), []
    h = hashlib.sha256()
    require({p.stem for p in RAW.glob('*.json')} == {r['case'] for r in rows}, 'Missing predictions')
    for item in rows:
        path = RAW / (item['case'] + '.json')
        entries.append(read_row(path, item['case'], item['tool'] not in seen, plan_hash))
        seen.add(item['tool'])
        h.update(bytes.fromhex(sha(path)))
    require(seen == set(TOOLS), 'Missing diagnostic tool')
    return entries, h.hexdigest()


def counts(entries):
    n = len(entries)
    return dict(cases=n, native=5*n, protected=5*n, score_and_report_pairs=4*n,
                trace_arrays=4*(n+30*sum(r['full'] for r in entries)), generated=5*n,
                generated_pairs=4*n, vocabulary_pairs=4*sum(r['text']['steps'] for r in entries),
                completed_groups=sum(r['text']['stop'] is not None and r['text']['nonempty']
                                     for r in entries))


def main(checkpoint):
    import mlx.core as mx
    require(mx.default_device() == mx.gpu, 'MLX GPU required')
    plan = validate()
    plan_hash = sha(PLAN)
    rows = cohort()
    require(not SEAL.exists(), 'Already sealed')
    RAW.mkdir(mode=0o700, exist_ok=True)
    weights = load_weights(HEAD)
    model, tok, verify = load_pinned(checkpoint, MANIFEST)
    engine, reviews = Record(model, tok), FixtureReviews()
    canary(model,tok)
    rng = random.Random(ORDER)
    start, runs, seen = time.monotonic(), 0, set()
    for idx, item in enumerate(rows,1):
        full = item['tool'] not in seen
        seen.add(item['tool'])
        path = RAW / (item['case'] + '.json')
        names = list(PANEL)
        rng.shuffle(names)
        if path.exists():
            read_row(path, item['case'], full, plan_hash)
            continue
        row = assess(engine, reviews, item, weights, verify, names, full)
        row.update(case=item['case'], plan=plan_hash)
        row['text'] = explain(engine, reviews, item, row['report'], names)
        tmp = path.with_suffix(f'.{os.getpid()}.partial')
        write(tmp,row)
        tmp.replace(path)
        runs += 1
        if runs <= 2 or idx % 10 == 0:
            print(f'{idx}/{N} groups finished, {(time.monotonic()-start)/runs:.2f} seconds per CV', flush=True)
    require(engine.verify_parameters() == plan['parameters'], 'Parameter drift')
    verify()
    require(plan == validate() and rows == cohort(), 'Input drift')
    entries, digest = collect()
    write(SEAL, dict(counts=counts(entries), plan=plan_hash, predictions=digest, batch_control=True,
                     verified_parameters=plan['parameters']))
    print('Run sealed. No outcome comparisons made.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    main(parser.parse_args().checkpoint)
