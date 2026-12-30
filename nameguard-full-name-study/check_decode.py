"""Supplementary five-row cache control on synthetic tokens only."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from lock import MANIFEST, OUT, PLAN, require, sha, validate, write
from common import _Engine, ids, load_pinned


def streams(tok):
    # The first and last prompts match. A shared first step tests prompt memory,
    # then the duplicate splits and all rows receive the same three-token suffix.
    symbols = {c: ids(tok, c) for c in 'ABCDEFGHIJKLM'}
    require(all(len(v) == 1 for v in symbols.values()) and
            len(set(symbols.values())) == len(symbols), 'Invalid control alphabet')
    prefix = ids(tok, 'Repeat the letter ')
    tail = ids(tok, ' in your answer.')
    return [(prefix + symbols[a] + tail, tuple(symbols[c][0] for c in 'E' + b + 'KLM'))
            for a, b in zip('ABCDA', 'FGHIJ', strict=True)]


def decode(model, rows):
    """Follow language.explain's embedding, cache and projection path with fixed IDs."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    prompts, forced = zip(*rows, strict=True)
    prefixes = []
    for prompt in prompts:
        bank = model.model.embed_tokens(mx.array(prompt)[None])
        mx.eval(bank)
        prefix = mx.take(bank, mx.arange(len(prompt)), axis=1)
        mx.eval(prefix)
        prefixes.append(prefix)
    batch = mx.concatenate(prefixes, axis=0)
    cache = make_prompt_cache(model)
    h = model.model(mx.array(prompts), cache=cache, input_embeddings=batch)[:, -1:]
    for tokens in (None, *zip(*forced, strict=True)):
        if tokens is not None:
            h = model.model(mx.array(tokens)[:, None], cache=cache)
        z = model.model.embed_tokens.as_linear(h.astype(mx.float32)).astype(mx.float32)
        a = np.asarray(z)
        require(a.shape == (5, 1, 151936) and np.isfinite(a).all(), 'Invalid control logits')
        yield tuple(row.tobytes() for row in a)


def check(model, rows):
    reference = list(decode(model, rows))
    require(len(reference) == 1 + len(rows[0][1]), 'Incomplete control')
    duplicates = distinct = 0
    for step, logits in enumerate(reference):
        histories = [prompt + forced[:step] for prompt, forced in rows]
        for i, j in combinations(range(5), 2):
            same = histories[i] == histories[j]
            require((logits[i] == logits[j]) == same, f'History control failed at step {step}')
            duplicates += int(same)
            distinct += int(not same)

    def compare(order):
        replay = decode(model, [rows[i] for i in order])
        for step, (expected, actual) in enumerate(zip(reference, replay, strict=True)):
            require(actual == tuple(expected[i] for i in order),
                    f'Batch composition changed control logits at step {step}')

    compare((2, 4, 1, 0, 3))
    # An operation that mixes rows symmetrically could pass a permutation alone.
    for i in range(5):
        compare((i,) * 5)
    return dict(streams=5, unique_prompts=len({p for p, _ in rows}),
                prompt_tokens=len(rows[0][0]), forced_steps=len(reference)-1,
                vocabulary_size=151936, duplicate_history_pairs=duplicates,
                distinct_history_pairs=distinct, permuted_row_matches=5*len(reference),
                homogeneous_row_matches=25*len(reference))


def main(checkpoint):
    import mlx.core as mx
    require(mx.default_device() == mx.gpu, 'MLX GPU required')
    output = OUT / 'cache_control.json'
    require(not output.exists(), 'Control already recorded')
    plan = validate()
    plan_hash, script_hash = sha(PLAN), sha(Path(__file__))
    model, tok, verify = load_pinned(checkpoint, MANIFEST)
    engine = _Engine(model, tok)
    counts = check(model, streams(tok))
    require(engine.verify_parameters() == plan['parameters'], 'Parameter drift')
    verify()
    require(validate() == plan and sha(PLAN) == plan_hash and sha(Path(__file__)) == script_hash,
            'Control inputs changed')
    write(output, dict(plan=plan_hash, diagnostic=script_hash, verified_parameters=plan['parameters'],
                       counts=counts, passed=True))
    print('Synthetic cache control passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    main(parser.parse_args().checkpoint)
