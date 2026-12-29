"""Seeded structural stress sweep and stale-evidence negative control. No model calls."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import random
from panels import (fixtures, FixtureReviews, make_request, fixed_policy, read, sha, PEER)
from repair import ContractError, MANIFEST, Policy, prepare, require
from run import save


def strings():
    rng = random.Random(21173)
    symbols = ("Ab", " ", "Y", "Ā", "ç", "ø", "sa", "ji", "김", "न", "雷", "א", "ل", "Ñ",
               "\u0301", "\u200d", "\u00a0", "\t", "\n", "\r", "’", ".", "<|im_end|>", "🦋")
    for i in range(1024):
        # Unique interior stamp makes this a mechanical test of Unicode field handling.
        # It deliberately avoids registry collisions, which are tested separately.
        draw = lambda: "".join(rng.choices(symbols,k=rng.randint(0,14)))
        yield draw()+f"Q{i:04d}Z"+draw()


def run(checkpoint, output):
    from transformers import AutoTokenizer
    files = read(MANIFEST)["files"]
    for f in ("tokenizer.json","tokenizer_config.json","chat_template.jinja"):
        require(sha(checkpoint/f)==files[f]["sha256"],"Wrong tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    reviewers = FixtureReviews()
    out = {}
    for label,(prefix,suffix) in fixtures.LAYOUTS.items():
        def render(name):
            return fixtures.rendered(tokenizer,name,prefix,suffix+"Evidence: active license.")
        contract,margin,anchor = fixed_policy(tokenizer,render,fixtures.FIT_NAMES)
        policy = Policy.approve(reviewers.authority,tokenizer,
                                make_request(reviewers,render,margin,anchor)[0])
        require(policy.target==contract.evidence,"Wrong contract")
        c = Counter()
        for name in strings():
            wire,*_ = make_request(reviewers,render,margin,name)
            route = prepare(reviewers.authority.verify(wire),tokenizer,policy)
            bank = route.original+route.extra
            require(tuple(bank[j] for j in route.take)==contract.evidence,"Route mismatch")
            c["exact"]+=1
            c["extra_rows"]+=len(route.extra)
            def changed(n):
                return fixtures.rendered(tokenizer,n,prefix,suffix+"Evidence: expired license.")
            alternate,*_ = make_request(reviewers,changed,margin,name)
            doc = reviewers.authority.verify(alternate)
            try:
                prepare(doc,tokenizer,policy)
            except ContractError as error:
                require(str(error)=="Evidence changed","Wrong rejection reason")
                c["different_evidence_rejected"]+=1
            else:
                raise ValueError("Stale evidence accepted")
        out[label]=c
        print(label,c,flush=True)
    save(output,dict(counts=out,source=sha(Path(__file__)),seed=21173,
                     scope="Tokenizer and dual test credentials only. No model calls."))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.checkpoint,args.out)
