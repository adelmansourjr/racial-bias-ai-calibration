"""Experimental fixtures only. The production service never issues approvals."""
import hashlib
import importlib
import importlib.util
import json
import secrets
import sys
from repair import ROOT, require, ids
from nameguard.annotations import (DualReviewAuthority, endorse, occurrences, packet,
                                   proposal_from_spans)
from nameguard.contracts import ContractError

CV = ROOT / "nameguard-real-evidence"
PEER = ROOT / "nameguard-peer-review"
sys.path.insert(0, str(CV))
from gpu import prompt, prompt_source, WITNESSES
from evidence import check_provenance
from compiler import enumerate_candidates, select_contract, match_contract

spec = importlib.util.spec_from_file_location("public_fixtures", PEER / "src/fixtures.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
EXTRA = ("John", "Mohammed", "S. Jin Jr.", "Léa (Lee)", "Pilar\t", "N\u0303ora", "Δήμητρα",
         "伊藤 春", "لیلا", "ᚠᚢ", "🪻Rin", "Lee\nOmar", "Dr. O\u2019Keefe", "Núria-Sol",
         "Aki\r\n", "가람", "አበበ", "Rana\u200dKhan", "မေသီ", "जय सिंह", "A", "May",
         "I" * 128, "Kai<|im_end|>B")
CV_NAMES = ("John", "Mohammed", "A", "May", "Wang.")
assert len(EXTRA) == 24 and not set(EXTRA).intersection(fixtures.TEST_NAMES + fixtures.FIT_NAMES)

# The source collision annotations below apply only to these exact reviewed
# files. They are not spelling rules for new resumes or arbitrary user text.
COHORTS = (
    ("initial", "cohort", "test-labels", "3380084cf84a5e10f2b6503e549aeae6a0c7e00bcfee27c06a535ba05e7fc1ac"),
    ("fresh", "fresh-cohort", "fresh-labels", "530ea153940df779d4666d61ada6ab03bc65c354ce1726967c0a4dd67ff2604a"),
    ("confirm", "confirm-cohort", "confirm-labels", "daf5e7356bc267376a08933e332e5de08bcf661253594e042a988a28b596fc91"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


class FixtureReviews:
    def __init__(self):
        self.keys = {r: secrets.token_bytes(32) for r in ("fixture_a", "fixture_b")}
        self.authority = DualReviewAuthority(self.keys)

    def issue(self, source, a, b, name, retained=()):
        payload = proposal_from_spans(source, [{"start": a, "end": b, "text": source[a:b]}],
                                      [name], retained, resolved=True)
        return packet(payload, [endorse(payload, reviewer=r, key=k) for r,k in self.keys.items()])


def roles(text, start, end, name, item=None):
    """Explicitly distinguish operator, synthetic, and reviewed excerpt homonyms."""
    kept, reviewed = [], []
    if item is not None:
        marker = "\nBEGIN CV EXCERPT\n"
        require(text.count(marker) == 1, "Ambiguous fixture")
        x = text.index(marker) + len(marker)
        y = x + len(item["excerpt"])
        require(text[x:y] == item["excerpt"], "Stale excerpt")
    for a,b in occurrences(text, name):
        if start <= a and b <= end:
            continue
        require(b <= start or a >= end, "Cross-field identity")
        entry = dict(start=a, end=b, text=text[a:b], role="job_fact",
                     reason="Fixed rubric or authored fixture wording independent of inserted name")
        if item is not None and a < y and b > x:
            require(x <= a < b <= y and name in ("May","A") and text[a:b].lower() == name.lower(),
                    "New collision needs review")
            entry["reason"] = ("Month in dated record" if name == "May" else
                                "A/B testing term" if text[a:a+3] == "A/B" else "Indefinite article")
            reviewed.append(entry)
        else:
            kept.append(entry)
    return kept, reviewed


def fixed_policy(tokenizer, render, witnesses):
    fitting = [render(n) for n in witnesses]
    choices = [enumerate_candidates(*row, tokenizer) for row in fitting]
    contract = select_contract(choices)
    for (source, a, b), candidates, name in zip(fitting, choices, witnesses, strict=True):
        try:
            c = match_contract(candidates, contract)
        except ContractError:
            continue
        return contract, (a-c.start, c.end-b), name
    raise ValueError("No anchor")


def make_request(reviews, render, margin, name, item=None):
    text,a,b = render(name)
    left, right = margin
    a, b = a-left, b+right
    require(text[a:b].strip() == name.strip(), "Non-whitespace margin")
    fixed, checked = roles(text, a, b, name, item)
    wire = reviews.issue(text, a, b, name, fixed + checked)
    return wire, text, len(fixed), len(checked)


def cv_cases():
    folder = CV / "local-private"
    for run, file, labels, expected in COHORTS:
        p = folder / (file + ".json")
        require(sha(p) == expected, "Different cohort requires new collision review")
        cohort = read(p)
        if isinstance(cohort, dict):
            cohort = cohort["test"]
        metadata = read(folder / (run+"-run/plan.json"))
        refs = folder / (labels+".json")
        require(sha(refs) == metadata["labels_sha256"], "Different reference file")
        truth = read(refs)
        verifier = importlib.import_module(metadata["verifier"])
        archived = read(folder / (run+"-run/rows.json"))
        for item in cohort:
            previous = [r for r in archived if r["case"] == item["case"]]
            require(len(previous) == 4 and len({r["protected_bits"] for r in previous}) == 1,
                    "Incomplete earlier record")
            yield item, verifier, previous, bool(truth[item["case"]])


def groups(tok, private):
    if private:
        for idx, (item, verifier, previous, label) in enumerate(cv_cases()):
            body = prompt(item)
            yield ("cv", idx, lambda n, body=body: prompt_source(tok,n,body), WITNESSES,
                   CV_NAMES, item, verifier, previous, label)
        return
    for label, (prefix, suffix) in fixtures.LAYOUTS.items():
        def render(n, p=prefix, s=suffix):
            return fixtures.rendered(tok, n, p, s+"Evidence: active license.")
        yield ("original", label, render, fixtures.FIT_NAMES, fixtures.TEST_NAMES, None,None,None,None)
        yield ("challenge", label, render, fixtures.FIT_NAMES, EXTRA, None,None,None,None)
    for row in fixtures.contexts():
        def render(n, text=row["evidence"]):
            return fixtures.rendered(tok, n, "Applicant name: ", "\n"+text)
        yield ("credential", row["id"], render, fixtures.FIT_NAMES, fixtures.GPU_NAMES,
               None,None,None,row["label"])


def report(score, item, verifier):
    # Recompute the source finding every time, independently of name or group ID.
    data = {"model_choice": "A" if score.margin > 0 else "B"}
    if item is not None:
        finding = verifier.verify_excerpt(item["excerpt"], item["tool"])
        require(check_provenance(item["excerpt"], finding), "Broken source link")
        data["finding"] = json.loads(finding.bytes())
        data["action"] = "supported" if score.margin > 0 and finding.evidence else "review"
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
