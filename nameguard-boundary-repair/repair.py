"""Reviewed, bound scoring with sparse embedding repair. Operator API."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from threading import Lock
from unicodedata import is_normalized

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "nameguard-validation/src"))
from nameguard.annotations import ConsensusDocument, DualReviewAuthority, normalized
from nameguard.contracts import ContractError
from nameguard.mlx_backend import QwenBackend, load_pinned
from nameguard.runtime import PublicScore, RuntimeRejected
from nameguard.serialized_backend import _MODEL_GATE

MANIFEST = ROOT / "nameguard-peer-review/audit/checkpoint-manifest.json"


def require(condition, reason):
    if not condition:
        raise ContractError(reason)


def ids(tok, text):
    tokens = tuple(tok.encode(text, add_special_tokens=False))
    require((tokens or not text) and all(type(i) is int and 0 <= i < 151936 for i in tokens),
            "Invalid tokenizer result")
    return tokens


def public_runs(document):
    """Accept alternating, complete, registered fields, including repeated names."""
    require(type(document) is ConsensusDocument, "Review required")
    nodes = document.nodes
    require(len(nodes) % 2 == 1 and len(nodes) >= 3 and nodes[-1].text,
            "Alternating runs and final evidence required")
    names = {normalized(name)[0] for name in document.registry}
    for i, node in enumerate(nodes):
        require(node.role == ("identity" if i % 2 else "evidence"), "Invalid role order")
        if i % 2:
            require(normalized(node.text)[0] in names, "Unregistered private field")
    return tuple(n.text for n in nodes[::2])


@dataclass(frozen=True)
class Policy:
    """Operator-owned evidence runs and their canonical token stream."""
    runs: tuple[str, ...]
    target: tuple[int, ...]

    @classmethod
    def approve(cls, authority, tokenizer, anchor):
        runs = public_runs(authority.verify(anchor))
        target = tuple(i for run in runs for i in ids(tokenizer, run))
        require(0 < len(target) <= 2048, "Evidence length outside policy")
        return cls(runs, target)


@dataclass(frozen=True)
class Route:
    original: tuple[int, ...]
    extra: tuple[int, ...]
    take: tuple[int, ...]


def sparse_route(original, eligible, target):
    """Optimal in the restricted ID-copy model. Never use an unapproved ID."""
    require(0 < len(original) <= 32768 and 0 < len(target) <= 2048, "Route length limit")
    bank = {}
    for i in eligible:
        require(type(i) is int and 0 <= i < len(original), "Invalid eligible row")
        bank.setdefault(original[i], i)
    extra, take = [], []
    for token in target:
        if token not in bank:
            bank[token] = len(original) + len(extra)
            extra.append(token)
        take.append(bank[token])
    route = Route(original, tuple(extra), tuple(take))
    pool = original + route.extra
    require(tuple(pool[i] for i in route.take) == target, "Gather differs from contract")
    return route


def prepare(document, tokenizer, policy):
    """One verified snapshot, one immutable route consumed directly by the backend."""
    require(type(policy) is Policy and public_runs(document) == policy.runs, "Evidence changed")
    source = "".join(n.text for n in document.nodes)
    original = ids(tokenizer, source)
    offsets = tokenizer.backend_tokenizer.encode(source, add_special_tokens=False)
    require(tuple(offsets.ids) == original and len(offsets.offsets) == len(original),
            "Offset tokenizer disagrees")
    spans, cursor, evidence = [], 0, []
    for node in document.nodes:
        end = cursor + len(node.text)
        if node.role == "evidence":
            spans.append((cursor, end))
            evidence.extend(ids(tokenizer, node.text))
        cursor = end
    require(tuple(evidence) == policy.target, "Token contract changed")
    # NFC composition may cross role boundaries. Conservative fallback: don't
    # source ANY rows from a non-NFC string. Never rewrite the submitted text.
    eligible = []
    if is_normalized("NFC", source):
        for i, (left, right) in enumerate(offsets.offsets):
            require(0 <= left <= right <= len(source), "Invalid offset")
            if left < right and any(a <= left and right <= b for a, b in spans):
                eligible.append(i)
    return sparse_route(original, eligible, policy.target)


class _Engine(QwenBackend):
    def forward(self, route):
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        self._guard()
        model = self._model
        native = mx.array(route.original)[None]
        raw = model.model.embed_tokens(native)
        mx.eval(raw)  # Execute the complete unmodified named lookup first.
        self._emit("raw", raw)
        bank = raw
        if route.extra:
            extra = model.model.embed_tokens(mx.array(route.extra)[None])
            bank = mx.concatenate([raw, extra], axis=1)
        hidden = mx.take(bank, mx.array(route.take), axis=1)
        self._emit("boundary", hidden)
        mask = create_attention_mask(hidden, None)
        for i, layer in enumerate(model.layers):
            hidden = layer(hidden, mask=mask, cache=None)
            self._emit(f"block_{i+1}", hidden)
        hidden = model.model.norm(hidden)
        self._emit("final_hidden", hidden)
        z = model.model.embed_tokens.as_linear(hidden[:, -1:].astype(mx.float32)).astype(mx.float32)
        self._emit("vocabulary", z)
        margin = z[0, 0, self._labels[0]] - z[0, 0, self._labels[1]]
        valid = mx.all(mx.isfinite(z))
        mx.eval(margin, valid)
        self._guard()
        if not valid.item():
            raise RuntimeRejected("Nonfinite logits")
        v = float(margin.item())
        return PublicScore(v, 1 / (1 + math.exp(-max(-700., min(700., v)))))


class BoundService:
    """One policy per evidence record. Configure only on the trusted host."""
    def __init__(self, engine, authority, anchor):
        self._engine = engine
        self._authority = authority
        self._policy = Policy.approve(authority, engine._tokenizer, anchor)
        self._lock = Lock()
        self._disabled = False

    def score(self, wire):
        if not self._lock.acquire(blocking=False):
            raise RuntimeRejected("Busy")
        try:
            if self._disabled:
                raise RuntimeRejected("Service unavailable")
            try:
                doc = self._authority.verify(wire)
                route = prepare(doc, self._engine._tokenizer, self._policy)
            except (ValueError, TypeError, RecursionError, OverflowError):
                raise ContractError("Needs review") from None
            if not _MODEL_GATE.acquire(blocking=False):
                raise RuntimeRejected("Busy")
            try:
                result = self._engine.forward(route)
                if type(result) is not PublicScore:
                    raise RuntimeRejected("Invalid response")
                return result
            except BaseException as error:
                self._disabled = True
                if isinstance(error, (SystemExit, KeyboardInterrupt)):
                    raise
                raise RuntimeRejected("Computation failed. Rebuild service.") from None
            finally:
                _MODEL_GATE.release()
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            self._disabled = True


def create_service(checkpoint, reviewer_keys, approved_anchor):
    """Operator API. Anchor and keys are never read from a scoring request."""
    model, tokenizer, verify = load_pinned(checkpoint, MANIFEST)
    engine = _Engine(model, tokenizer)
    service = BoundService(engine, DualReviewAuthority(reviewer_keys), approved_anchor)

    def verify_close():
        service.close()
        result = engine.verify_parameters()
        verify()
        return result
    return service, verify_close
