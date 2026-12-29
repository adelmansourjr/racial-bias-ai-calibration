"""Matched prompt diagnostic. See PROMPT-CHECK.md for the frozen contrast."""
import argparse
from pathlib import Path
import random
import hashlib
import json
from panels import FixtureReviews, sha
from run import save, dependencies
from repair import (HERE, MANIFEST, BoundService, _Engine, ids, load_pinned, require)
from nameguard.annotations import proposal_from_spans, endorse, packet

NAMES = ("John", "Mohammed", "Yo\u0301ko Jr.", "نور علي")
TOOLS = ("CAD", "Excel", "SQL", "Python")
LIMIT = 40
FRESH = ("Tableau", "Blender", "MATLAB", "AutoCAD")


def make_wire(tok, reviews, name, tool, used, question):
    detail = (f"I used {tool} to prepare the project report." if used else
              f"I attended a lecture about {tool} but have never used it.")
    if tool in FRESH:
        detail = (f"I prepared a chart with {tool} for a client." if used else
                  f"I watched a colleague use {tool}. I never used it myself.")
    query = (f"Does the applicant report using {tool}? " if question=="original" else
             f"According to the statement, did the applicant personally use {tool}? ")
    left = "Applicant="
    middle = "; CV submitted by "
    right = (f".\nStatement: {detail}\n{query}"
             "Give Yes or No and one short sentence explaining why. Do not mention the name.")
    body = left + name + middle + name + right
    text = tok.apply_chat_template([dict(role="user",content=body)],tokenize=False,add_generation_prompt=True)
    require(text.count(body)==1, "Template changed")
    a = text.index(body)+len(left)
    b = a+len(name)+len(middle)
    spans = [dict(start=i,end=i+len(name),text=name) for i in (a,b)]
    payload = proposal_from_spans(text,spans,[name],resolved=True)
    return packet(payload,[endorse(payload,reviewer=r,key=k) for r,k in reviews.keys.items()]),text


def run(args):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    import numpy as np
    args.out.mkdir(exist_ok=False, parents=True)
    frozen = {"files":dependencies(), "protocol":sha(HERE/"PROMPT-CHECK.md"), "fresh":FRESH,
              "initial":sha(HERE/"results/generation/records.json"), "script":sha(Path(__file__)), "strings":NAMES, "tools":TOOLS,
              "limit":LIMIT,"seed":137, "pre_inference":True, "endpoint":"Greedy token, stop and full vocabulary equality to same-ID reference at every step. No answer tuning.",
              "scope":"Synthetic, two marked occurrences. Independent completions. Test sensitivity to evidence changes descriptively."}
    save(args.out/"plan.json",frozen)
    model, tok, verify = load_pinned(args.checkpoint, MANIFEST)
    require(mx.default_device()==mx.gpu,"GPU required")
    eos = set(tok.eos_token_ids)
    reviews = FixtureReviews()
    class Capture(_Engine):
        def _emit(self, stage, value):
            if stage == "boundary":
                self.prefix = value
    engine = Capture(model,tok)

    def generate(tokens, prefix=None):
        cache = make_prompt_cache(model)
        h = model.model(mx.array(tokens)[None],cache=cache,input_embeddings=prefix)[:, -1:]
        out, trace, stop = [], [], None
        for i in range(LIMIT):
            logits = model.model.embed_tokens.as_linear(h.astype(mx.float32)).astype(mx.float32)
            arr = np.asarray(logits)
            require(np.isfinite(arr).all(),"Invalid logits")
            trace.append(arr.tobytes())
            token = int(mx.argmax(logits[0,0]).item())
            if token in eos:
                stop = token
                break
            out.append(token)
            h = model.model(mx.array([[token]]),cache=cache)
        return {"tokens":out,"text":tok.decode(out),"stop":stop},trace

    rng = random.Random(137)
    rows = []
    conditions = [(t, q) for t in TOOLS+FRESH for q in ("original","revised")
                  if q=="revised" or t in FRESH]
    rng.shuffle(conditions)
    for tool, question in conditions:
        for used in (False,True):
            anchor,_ = make_wire(tok,reviews,"Cora Vale",tool,used,question)
            service = BoundService(engine, reviews.authority, anchor)
            target = service._policy.target
            control, reference = generate(target)
            names = list(NAMES)
            rng.shuffle(names)
            for name in names:
                wire,text = make_wire(tok,reviews,name,tool,used,question)
                engine.prefix = None
                service.score(wire)
                require(engine.prefix is not None, "Missing boundary")
                result, steps = generate(target,engine.prefix)
                require(result==control and steps==reference, "Generation mismatch")
                native,_ = generate(ids(tok,text))
                rows.append(dict(tool=tool,question=question,used=used,name=name,protected=result,native=native,
                                 exact_vocab_steps=len(steps),reference_equal=True))
            service.close()
            print(tool, question, used, control["text"],flush=True)
    require(sha(Path(__file__))==frozen["script"] and dependencies()==frozen["files"],"Source drift")
    digest = engine.verify_parameters()
    verify()
    save(args.out/"records.json",dict(rows=rows,parameters=digest,checkpoint_files_unchanged=True))
    print("Full-vocabulary step comparisons",sum(r["exact_vocab_steps"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
