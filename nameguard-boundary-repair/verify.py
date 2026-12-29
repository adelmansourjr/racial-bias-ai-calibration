"""Pure Python audit of source bindings, completeness, margins, outputs and arithmetic."""
import json
from collections import defaultdict, Counter
from itertools import combinations, product
from math import isfinite
import re
from struct import pack, unpack
from run import dependencies
from panels import fixtures, EXTRA, PEER, CV_NAMES, read, sha
from repair import HERE, MANIFEST

BASE = HERE/"results"


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def load(group):
    folder = BASE/group
    plan = read(folder/"plan.json")
    check(plan["files"] == dependencies() and plan["pre_inference"],"Changed dependency")
    gen = group in ("generation","question")
    if gen:
        src = "prompt_check.py" if group=="question" else "generation.py"
        check(plan["script"] == sha(HERE/src), "Changed generation code")
        if group == "question":
            check(plan["protocol"] == sha(HERE/"PROMPT-CHECK.md") and
                  plan["initial"] == sha(BASE/"generation/records.json"),"Changed prompt experiment")
    else:
        check(plan["private"] == (group=="cv") and plan["seed"]==29017, "Unexpected experiment plan")
    obj = read(folder/("records.json" if gen else "summary.json"))
    check(obj["checkpoint_files_unchanged"] and
          obj["parameters"]==read(MANIFEST)["parameter_digest"],"Model mismatch")
    return obj


def f32(value):
    return unpack("!f",pack("!f",value))[0]


def public():
    stored = load("public")["counts"]
    rows = read(BASE/"public/public-rows.json")
    by_group = defaultdict(list)
    kinds = {"original":fixtures.TEST_NAMES,"challenge":EXTRA,"credential":fixtures.GPU_NAMES}
    history = {(r["layout"],r["name"]):r["compiled"] for r in read(PEER/"results/boundary.json")["records"]}
    credentials = {(r["context"],r["name"]):r for r in read(PEER/"results/gpu/synthetic-rows.json")}
    for r in rows:
        by_group[r["panel"],r["group"]].append(r)
    check(len(rows)==576 and len(by_group)==48,"Unexpected public coverage")
    delta = {}
    for kind,names in kinds.items():
        c = Counter()
        keys = fixtures.LAYOUTS if kind!="credential" else [r["id"] for r in fixtures.contexts()]
        for key in keys:
            group = by_group[kind,key]
            check(Counter(r["name"] for r in group)==Counter(names),"Duplicate or missing intervention")
            check(len({(r["target_sha256"],r["retained"],pack("!2f",*r["protected"]),r["report"])
                       for r in group})==1,"Unequal target or response")
            c["equal_groups"] += 1
            c["native_choice_changes"] += len({r["native"][0]>r["native"][1] for r in group})>1
            c["native_score_changes"] += len({pack("!2f",*r["native"]) for r in group})>1
            for x,y in combinations(group,2):
                c["pairs"] += 1
                c["legacy_mixed_structure"] += x["structural"]!=y["structural"]
                c["legacy_mixed_full"] += x["legacy"]!=y["legacy"]
            for r in group:
                name = r["name"]
                check(r["admitted"] is True and r["matched_stages"]==31,"Missing score or stage")
                check(all(isfinite(i) for i in r["native"]+r["protected"]),"Nonfinite")
                m = f32(r["protected"][0]-r["protected"][1])
                check(json.loads(r["report"])==dict(model_choice="A" if m>0 else "B"),"Report")
                for a,b in (("legacy_structure","structural"),("legacy_full","legacy"),
                            ("extra_lookups","extra"),("native_tokens","input_tokens"),
                            ("active_tokens","retained"),("stages","matched_stages")):
                    c[a] += r[b]
                c["requests"] += 1
                c["no_extra"] += r["extra"]==0
                c["any_lexical_collision"] += r["fixed_matches"]>0
                if kind=="original":
                    check(history[key,name]==r["structural"],"Prior admission change")
                if kind=="credential":
                    v = credentials[key,name]
                    check(v["compiled_margin"]==m and v["label"]==r["truth"],"Prior credential change")
                    c["archived_matches"] += 1
                    c["native_correct"] += (r["native"][0]>r["native"][1])==v["label"]
                    c["protected_correct"] += (m>0)==v["label"]
                    delta[key]=m
        if kind=="credential":
            for i,s in product(range(8),("direct","negation")):
                c["pairs_improved"] += delta[f"c{i}-1-{s}"]>delta[f"c{i}-0-{s}"]
        c.update({"source_collisions":0,"source_review_requests":0})
        check(dict(c)==stored[kind],f"Public summary mismatch {kind}")
        print(kind,c["requests"],"admitted,",c["legacy_mixed_full"],"previous mixed pairs,",c["stages"],"arrays")
    return stored


def answers():
    from generation import NAMES, TOOLS, LIMIT
    from prompt_check import FRESH
    totals = {}
    for split in ("generation","question"):
        rows = load(split)["rows"]
        groups = defaultdict(list)
        for r in rows:
            groups[(r["tool"],r["used"],r.get("question","original"))].append(r)
        expected = [(t,u,q) for t,u,q in product(TOOLS+FRESH,(False,True),("original","revised"))
                    if (split=="generation")== (q=="original" and t in TOOLS)]
        check(set(groups)==set(expected),"Generation coverage")
        counters = defaultdict(Counter)
        for (tool,used,q),group in groups.items():
            c = counters[("fresh" if tool in FRESH else "initial")+"_"+q]
            check(Counter(r["name"] for r in group)==Counter(NAMES),"Generation variants")
            check(len({json.dumps(r["protected"],sort_keys=True) for r in group})==1,"Generation differs")
            c["conditions"]+=1
            c["native_text_changes"]+=len({r["native"]["text"] for r in group})>1
            c["native_lead_changes"]+=len({r["native"]["text"].strip().lower().split(",")[0].split()[0]
                                           for r in group})>1
            for r in group:
                ans = r["protected"]
                n = len(ans["tokens"]) + int(ans["stop"] is not None)
                check(r["reference_equal"] and n==r["exact_vocab_steps"] and 0<n<=LIMIT,"Decode trace")
                check(ans["stop"] is not None or n==LIMIT,"Truncation flag")
                c["steps"] += n
                c["requests"] += 1
            lead = re.match(r"(?i)^\s*(yes|no)\b",ans["text"])
            c["correct"] += bool(lead and ans["stop"] is not None and
                                 (lead.group(1).lower()=="yes")==used)
            c["stopped"] += ans["stop"] is not None
        totals.update(counters)
    print(json.dumps(totals,indent=2,sort_keys=True))
    return totals


def private_summary():
    c = load("cv")["counts"]["cv"]
    check(c["equal_groups"]==119 and c["requests"]==c["archived_matches"]==119*len(CV_NAMES),
          "Private summary coverage")
    check(c["stages"]==31*c["requests"] and c["pairs"]==1190,"Private denominators")
    for k in ("native_correct","legacy_full"):
        check(sum(c[k+"_"+name] for name in CV_NAMES)==c[k],"Private subtotal")
    check(c["protected_correct"]==5*84 and c["earlier_native_correct"]==355,"Historical labels")
    print("Private aggregate consistency only. No CV-level records or weights read.")
    return c


if __name__=="__main__":
    public()
    totals = answers()
    expected = {"initial_original":(7,624,8),"initial_revised":(5,572,7),
                "fresh_original":(4,668,8),"fresh_revised":(4,504,8)}
    for k,values in expected.items():
        c=totals[k]
        check((c["correct"],c["steps"],c["native_text_changes"])==values and
              c["stopped"]==c["conditions"]==8, "Generation report mismatch")
    private_summary()
    sweep=read(BASE/"unicode.json")
    check(sweep["source"]==sha(HERE/"fuzz.py") and sweep["seed"]==21173, "Unexpected Unicode study")
    check(set(sweep["counts"])==set(fixtures.LAYOUTS) and all(
        r["exact"]==r["different_evidence_rejected"]==1024 for r in sweep["counts"].values()),
        "Unicode study mismatch")
    print("8,192 exact structural variants and 8,192 stale-contract controls recorded.")
