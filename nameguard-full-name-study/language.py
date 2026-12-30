"""Five separately gathered embeddings, five cache rows and full-vocabulary checking."""
import json
import hashlib
import numpy as np
from lock import LIMIT, PANEL, require
from common import prompt
from evaluate import reviewed
from repair import Policy, prepare


def instruction(item, action):
    require(action in ('support', 'review'), 'Invalid action')
    return (prompt(item).split('\nEND CV EXCERPT')[0] +
            f'\nEND CV EXCERPT\nA screening aid assigned {action} to the claim of '
            f'using {item["tool"]}. In one short sentence explain the evidence or '
            'the uncertainty in the excerpt. Do not mention the name.')


def canary(model, tok):
    """Two different prompts of length one must stay distinct when batched."""
    import mlx.core as mx
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in ('A','B')]
    require(ids[0] != ids[1], 'Control token collision')
    x = mx.array([[ids[0]], [ids[1]], [ids[0]]])
    h = model.model(x, input_embeddings=model.model.embed_tokens(x))[:, -1:]
    z = model.model.embed_tokens.as_linear(h.astype(mx.float32)).astype(mx.float32)
    a = np.asarray(z)
    require(np.isfinite(a).all() and a[0].tobytes() == a[2].tobytes()
            and a[0].tobytes() != a[1].tobytes(), 'Batch control failed')


def explain(engine, reviews, item, report, names):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    model, tok = engine._model, engine._tokenizer
    target, anchor, issue = reviewed(reviews, tok, item, instruction(item,json.loads(report)['action']))
    policy = Policy.approve(reviews.authority, tok, anchor)
    require(target == policy.target, 'Language policy drift')
    prefixes, originals = [], set()
    engine._guard()
    for name in names:
        wire, tokens, count = issue(name)
        route = prepare(reviews.authority.verify(wire), tok, policy)
        require(not count and tokens == route.original, 'Language prompt drift')
        originals.add(tokens)
        bank = model.model.embed_tokens(mx.array(tokens)[None])
        mx.eval(bank)
        if route.extra:
            bank = mx.concatenate([bank, model.model.embed_tokens(mx.array(route.extra)[None])], axis=1)
        prefix = mx.take(bank, mx.array(route.take), axis=1)
        mx.eval(prefix)
        prefixes.append(prefix)
    require(len(originals) == len(prefixes) == len(PANEL), 'Missing distinct named requests')
    batch = mx.concatenate(prefixes, axis=0)
    a = np.asarray(batch.astype(mx.float32))
    require(np.isfinite(a).all() and a.shape == (5,len(target),1536)
            and all(row.tobytes() == a[0].tobytes() for row in a[1:]), 'Routed prompts differ')
    cache = make_prompt_cache(model)
    h = model.model(mx.array([target] * 5), cache=cache, input_embeddings=batch)[:, -1:]
    answers = [[] for _ in names]
    stop = None
    for step in range(LIMIT):
        z = model.model.embed_tokens.as_linear(h.astype(mx.float32)).astype(mx.float32)
        require(z.shape == (5,1,151936), 'Vocabulary shape')
        bits = z.view(mx.uint32)
        ok = mx.all(mx.isfinite(z)) & mx.all(bits[1:] == bits[:1])
        next_ids = mx.argmax(z[:,0,:], axis=-1)
        mx.eval(ok, next_ids)
        tokens = next_ids.tolist()
        require(ok.item() and len(set(tokens)) == 1, 'Generated distributions differ')
        if tokens[0] in tok.eos_token_ids:
            stop = tokens[0]
            break
        for answer, token in zip(answers, tokens, strict=True):
            answer.append(token)
        if step + 1 < LIMIT:
            h = model.model(next_ids[:,None], cache=cache)
    engine._guard()
    texts = [tok.decode(ans).encode('utf-8') for ans in answers]
    require(len(set(texts)) == 1 and all(ans == answers[0] for ans in answers), 'Explanation mismatch')
    return dict(steps=step+1, stop=stop, nonempty=bool(texts[0].strip()),
                digest=hashlib.sha256(texts[0]).hexdigest())
