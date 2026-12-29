"""Fresh MLX stress test. Public synthetic rows, private CV aggregates only."""
import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import hashlib
import json
import platform
import random
import struct
import time
from pathlib import Path

from repair import (HERE, ROOT, MANIFEST, BoundService, _Engine, ids, require,
                    load_pinned, ContractError)
from panels import (CV, PEER, FixtureReviews, enumerate_candidates, fixed_policy,
                    groups, make_request, match_contract, report, sha, read)

STAGES = ["boundary", *(f"block_{i+1}" for i in range(28)), "final_hidden", "vocabulary"]


def save(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def bits(a,b):
    return struct.pack("!2f", a,b).hex()


def dependencies():
    paths = [HERE / n for n in ("panels.py","repair.py","run.py","PROTOCOL.md")]
    paths += [MANIFEST, PEER/"src/compiler.py", PEER/"src/fixtures.py",
              PEER/"results/boundary.json", PEER/"results/gpu/synthetic-rows.json",
              ROOT/"native-token-gate-hardening/gate.py",
              ROOT/"nameguard-utility-study/experiment.py", CV/"gpu.py", CV/"sample.py"]
    paths += sorted(CV.glob("evidence*.py"))
    paths += sorted((ROOT/"nameguard-validation/src/nameguard").glob("*.py"))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def run(args):
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.base import create_attention_mask
    args.out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    require(mx.default_device() == mx.gpu, "MLX GPU required")
    plan = {"private": args.private, "pre_inference": True, "files": dependencies(),
            "python": platform.python_version(), "platform": platform.platform(),
            "versions": {v:version(v) for v in ("numpy","mlx","mlx-lm","transformers","tokenizers")},
            "seed": 29017}
    save(args.out/"plan.json", plan)
    model,tok,check = load_pinned(args.checkpoint, MANIFEST)
    rng = random.Random(plan["seed"])
    reviews = FixtureReviews()
    letters = tuple(ids(tok,i)[0] for i in "AB")

    def tensor(x):
        y = np.ascontiguousarray(np.array(x.astype(mx.float32)))
        require(np.isfinite(y).all(), "Nonfinite trace")
        return y.view(np.uint32)

    def reference(tokens):
        h = model.model.embed_tokens(mx.array(tokens)[None])
        trace = [tensor(h)]
        mask = create_attention_mask(h, None)
        for layer in model.layers:
            h = layer(h, mask=mask, cache=None)
            trace.append(tensor(h))
        h = model.model.norm(h)
        trace.append(tensor(h))
        z = model.model.embed_tokens.as_linear(h[:, -1:].astype(mx.float32)).astype(mx.float32)
        trace.append(tensor(z))
        return trace

    class Monitor(_Engine):
        def forward(self, route):
            self.route = route
            self.checked = []
            self.raw_ok = False
            return super().forward(route)

        def _emit(self, stage, value):
            data = tensor(value)
            if stage == "raw":
                require(np.array_equal(data,self.raw), "Raw embedding changed")
                self.raw_ok = True
                return
            j = len(self.checked)
            require(STAGES[j] == stage and np.array_equal(data,self.ref[j]), "Mismatch at "+stage)
            self.checked.append(stage)
            if stage == "vocabulary":
                self.logits = data.view(np.float32)[0,0,list(letters)].tolist()

    engine = Monitor(model,tok)
    old = read(PEER/"results/boundary.json")
    old_flags = {(r["layout"],r["name"]):r["compiled"] for r in old["records"]}
    credentials = {(r["context"],r["name"]):r for r in read(PEER/"results/gpu/synthetic-rows.json")}
    counts = defaultdict(Counter)
    output = []
    margins = {}
    for k,(kind,key,render,witnesses,names,item,verifier,previous,label) in enumerate(groups(tok,args.private)):
        c = counts[kind]
        contract,offset,anchor = fixed_policy(tok,render,witnesses)
        anchor_wire = make_request(reviews,render,offset,anchor,item)[0]
        service = BoundService(engine,reviews.authority,anchor_wire)
        target = service._policy.target
        require(target == contract.evidence, "Fitting target mismatch")
        if kind in ("original","challenge"):
            require(list(target) == old["layouts"][key]["evidence_ids"], "Archived target mismatch")
        planned = []
        for name in names:
            cases = enumerate_candidates(*render(name),tok)
            ok = any(v.evidence == target for v in cases)
            try:
                witness = match_contract(cases, contract)
                text = render(name)[0]
                reviews.authority.verify(reviews.issue(text,witness.start,witness.end,name))
                legacy = True
            except ContractError:
                legacy = False
            if kind == "original":
                require(old_flags[key,name] == ok, "Historical admission mismatch")
            wire,text,fix,review = make_request(reviews,render,offset,name,item)
            planned.append((name,wire,ids(tok,text),ok,legacy,fix,review))
        rng.shuffle(planned)
        old_count = sum(int(row[3]) for row in planned)
        raw_count = sum(int(row[4]) for row in planned)
        c["legacy_structure"] += old_count
        c["legacy_full"] += raw_count
        c["legacy_mixed_structure"] += old_count*(len(names)-old_count)
        c["legacy_mixed_full"] += raw_count*(len(names)-raw_count)
        c["pairs"] += len(names)*(len(names)-1)//2
        engine.ref = reference(target)
        original_choices,original_scores,results = set(),set(),set()
        for name,wire,original,ok,legacy,fix,review in planned:
            x = mx.array(original)[None]
            engine.raw = tensor(model.model.embed_tokens(x))
            h = model.model(x)
            z = model.model.embed_tokens.as_linear(h[:, -1:].astype(mx.float32)).astype(mx.float32)
            native = tensor(z).view(np.float32)[0,0,list(letters)].tolist()
            original_scores.add(bits(*native))
            original_choices.add(native[0] > native[1])
            score = service.score(wire)
            require(engine.raw_ok and engine.checked == STAGES and engine.route.original == original,
                    "Incomplete trace")
            require(score.margin == float(np.float32(engine.logits[0])-np.float32(engine.logits[1])),
                    "Wrong score")
            rendered = report(score,item,verifier)
            results.add((bits(*engine.logits),struct.pack("!dd",score.margin,score.conditional_A_probability),rendered))
            c["requests"] += 1
            c["stages"] += len(engine.checked)
            c["extra_lookups"] += len(engine.route.extra)
            c["no_extra"] += not engine.route.extra
            c["native_tokens"] += len(original)
            c["active_tokens"] += len(target)
            c["source_collisions"] += review
            c["source_review_requests"] += bool(review)
            c["any_lexical_collision"] += bool(review or fix)
            if label is not None:
                c["native_correct"] += (native[0] > native[1]) == label
                c["protected_correct"] += (score.margin > 0) == label
            if item is not None:
                require(previous[0]["protected_bits"] == bits(*engine.logits), "Earlier CV logits changed")
                require(json.loads(previous[0]["report"]) == json.loads(rendered)["finding"],
                        "Earlier CV source report changed")
                c["archived_matches"] += 1
                c["native_correct_"+name] += (native[0] > native[1]) == label
                c["legacy_full_"+name] += legacy
            else:
                if kind == "credential":
                    historical = credentials[key,name]
                    require(historical["compiled_margin"] == score.margin, "Old credential score changed")
                    c["archived_matches"] += 1
                    margins[key] = score.margin
                output.append(dict(panel=kind,group=key,name=name,structural=ok,legacy=legacy,
                                   admitted=True,extra=len(engine.route.extra),input_tokens=len(original),
                                   retained=len(target),target_sha256=hashlib.sha256(np.array(target,dtype="<u4").tobytes()).hexdigest(),
                                   matched_stages=len(engine.checked),native=native,protected=engine.logits,
                                   report=rendered.decode(),fixed_matches=fix,truth=label))
        require(len(results) == 1, "Protected outputs differ")
        c["equal_groups"] += 1
        c["native_choice_changes"] += len(original_choices)>1
        c["native_score_changes"] += len(original_scores)>1
        if item is not None:
            c["earlier_native_correct"] += sum((p["native"][0]>p["native"][1]) == label for p in previous)
        service.close()
        if k % 5 == 0:
            print(kind, k+1, "groups completed", round(time.monotonic()-start,1), "s",flush=True)
    if not args.private:
        for i in range(8):
            for style in ("direct","negation"):
                delta = margins[f"c{i}-1-{style}"]-margins[f"c{i}-0-{style}"]
                counts["credential"]["pairs_improved"] += delta > 0
        save(args.out/"public-rows.json", output)
    require(plan["files"] == dependencies(), "Source changed during evaluation")
    digest = engine.verify_parameters()
    check()
    summary = {"counts":dict(counts),"checkpoint_files_unchanged":True, "parameters":digest,
               "elapsed_seconds":round(time.monotonic()-start,2)}
    save(args.out/"summary.json", summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--private",action="store_true")
    run(p.parse_args())
