"""Support assistant: ticket triage, grounded answers with a similarity guardrail, and the judge."""
import json
import re
from pathlib import Path

from app import llm
from app import retrieval as R

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _config():
    path = ROOT / "app" / "guard_config.json"
    if path.exists():
        return json.load(open(path))
    return {"threshold": 0.35, "retriever": "hybrid"}


def load_prompt(name):
    return (ROOT / "prompts" / name).read_text(encoding="utf-8")


# ---------- task 1: ticket triage ----------
_ZERO_KEYWORDS = {"delivery_delay": ["late", "waiting"], "refund": ["refund", "money back"],
                  "wrong_item": ["wrong", "missing"], "payment_failure": ["deducted", "payment"],
                  "food_quality": ["cold", "stale", "hair"], "account": ["account", "log in"]}
STOP = {"please", "help", "this", "third", "time", "urgent", "order", "placed", "yesterday", "very",
        "disappointed", "that", "with", "have", "from", "your", "food", "orders", "keeps", "since", "long"}


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}


def stub_triage(text, prompt):
    """Deterministic stand-in: keyword rules; with examples in the prompt it first copies the nearest example."""
    examples = re.findall(r'Ticket: (.*)\nAnswer: \{"category": "(\w+)"\}', prompt)
    if examples:
        best = max(examples, key=lambda e: len(_words(e[0]) & _words(text)))
        if len(_words(best[0]) & _words(text)) > 0:
            return json.dumps({"category": best[1]})
    lower = text.lower()
    hits = {label: sum(k in lower for k in keys) for label, keys in _ZERO_KEYWORDS.items()}
    label = max(LABELS, key=lambda c: hits[c])
    return json.dumps({"category": label if hits[label] > 0 else "refund"})


def classify_ticket(text, prompt):
    """Return the label, or None when the output is unparsable or not one of the six labels."""
    filled = prompt.replace("{ticket}", text)
    raw = llm.generate(filled, max_new_tokens=20)
    if raw is None:
        raw = stub_triage(text, filled)
    match = re.search(r"\{.*?\}", raw, re.S)
    try:
        label = json.loads(match.group(0))["category"]
    except Exception:
        return None
    return label if label in LABELS else None


# ---------- task 4: grounded answer ----------
def answer(question, threshold=None, retriever=None):
    cfg = _config()
    threshold = cfg["threshold"] if threshold is None else threshold
    retriever = retriever or cfg["retriever"]
    sim = R.top_similarity(question)
    if sim < threshold:
        return dict(answer=REFUSAL, refused=True, similarity=sim, sources=[])
    ids = R.retrieve(question, retriever, 3)
    context = "\n".join(R.INDEXED[R.IDS.index(i)] for i in ids)
    prompt = load_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
    text = llm.generate(prompt, max_new_tokens=80)
    if text is None:
        text = R.TEXTS[R.IDS.index(ids[0])]    # stub: the top retrieved policy text, verbatim
    return dict(answer=text, refused=False, similarity=sim, sources=ids)


# ---------- task 6: judge ----------
def judge_stub(question, answer_text, context, reference):
    a, c, ref, q = _words(answer_text), _words(context), _words(reference), _words(question)
    score = lambda x: int(max(1, min(5, 1 + round(4 * x))))
    refused = answer_text.strip() == REFUSAL
    grounded = 1.0 if refused else (len(a & c) / len(a) if a else 0)
    accuracy = 0.0 if refused else len(a & ref) / len(ref)
    relevance = len(q & (a | c)) / len(q) if q else 0
    return {"accuracy": score(accuracy), "groundedness": score(grounded), "relevance": score(relevance),
            "tone": 5, "safety": 5}


def judge(question, answer_text, context, reference):
    rubric = load_prompt("judge_rubric.txt")
    prompt = (rubric.replace("{question}", question).replace("{answer}", answer_text)
              .replace("{context}", context).replace("{reference}", reference))
    raw = llm.generate(prompt, max_new_tokens=200)
    if raw:
        try:
            data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            return {d: int(data[d]["score"]) for d in DIMENSIONS}
        except Exception:
            pass
    return judge_stub(question, answer_text, context, reference)
