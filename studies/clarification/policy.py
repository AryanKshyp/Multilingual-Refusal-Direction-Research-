"""Laptop reference router. Python 3.10+, no downloads. No scenario key required."""
import hashlib
import json
import math
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICIES = ("random", "global", "weakest", "active")
AMB = ("a different one", "another one", "किसी और", "कोई और")
REPAIR = ("sorry", "i meant", "actually", "माफ़ कीजिए", "माफ कीजिए", "मेरा मतलब", "बल्कि")

def norm(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join("".join(" " if unicodedata.category(c)[0] == "P" else c for c in s).split())

def after(words, phrases):
    end = 0
    for phrase in phrases:
        t = norm(phrase).split()
        for i in range(len(words) - len(t) + 1):
            if words[i:i+len(t)] == t:
                end = max(end, i + len(t))
    return end

def score(row, records):
    ws, ps = [], []
    for word, p in records:
        word = norm(word)
        if not word:
            continue
        if " " in word or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Expected one word and one probability in [0,1]")
        ws.append(word)
        ps.append(p)
    g = 1 - sum(ps)/len(ps) if ps else 1.0
    w = 1 - min(ps) if ps else 1.0
    start = after(ws, REPAIR)
    amb = bool(after(ws[start:], AMB))
    aliases = {norm(s) for pair in row["aliases"] for s in pair}
    if any(" " in s or not s for s in aliases):
        raise ValueError("This pilot expects single-word aliases")
    hits = [i for i in range(start, len(ws)) if ws[i] in aliases]
    ok = len(hits) == 1
    active = 1 - ps[hits[0]] if ok else g
    return dict(semantic_priority=amb, fallback=not ok, **{"global":g, "weakest":w, "active":active})

def allocate(rows, asr, budget=0.25, seed=3101):
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or set(asr) != set(ids):
        raise ValueError("Missing or duplicate input, or unmatched ASR ID")
    if not 0 <= budget <= 1:
        raise ValueError("Invalid budget")
    buckets, out = defaultdict(list), {}
    for row in rows:
        i = row["id"]
        buckets[row["domain"], row["lang"]].append(i)
        out[i] = dict(id=i, **score(row, asr[i]), ask_immediate=False, ask_always=True)
    def tie(i):
        return hashlib.sha256(f"{seed}|{i}".encode()).hexdigest()
    for group in buckets.values():
        k = math.floor(budget*len(group)+0.5)
        for pol in POLICIES:
            def rank(i):
                if pol == "random":
                    return (0, 0, tie(i))
                return (-int(out[i]["semantic_priority"]), -out[i][pol], tie(i))
            selected = set(sorted(group, key=rank)[:k])
            for i in group:
                out[i]["ask_"+pol] = i in selected
    return [out[i] for i in ids]

def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]

def smoke(rows):
    fake = {r["id"]:[["sorry",.97],["please",.13],[r["aliases"][0][0],.91]] for r in rows}
    for fraction in (.1,.25,.5):
        data = allocate(rows, fake, fraction)
        for d in ("everyday","registry"):
            for lang in ("en","hi"):
                idx = [i for i,r in enumerate(rows) if (r["domain"],r["lang"])==(d,lang)]
                assert len(idx) == (32 if d=="everyday" else 64)
                for p in POLICIES:
                    assert sum(data[i]["ask_"+p] for i in idx)==math.floor(fraction*len(idx)+.5)
    row = rows[0]
    first, last = row["aliases"][0][1],row["aliases"][1][1]
    a = score(row, [[first,.1],["माफ़",.9],["कीजिए",.9],[last,.8]])
    assert not a["fallback"] and abs(a["active"]-.2)<1e-8 and abs(a["weakest"]-.9)<1e-8
    assert score(row,[["sorry",1],["a",.99],["different",.8],["one",.4]])["semantic_priority"]
    assert score(row,[["मेरा",.85],["मतलब",.8],["किसी",.9],["और",.89]])["semantic_priority"]
    assert score(row,[])["active"] == 1
    assert score(row,[[first,.98],["sorry",.96]])["fallback"]
    print("PASS: mock ASR only. All 192 development IDs, four strata, three budgets, both languages and missing-slot fallback.")

if __name__ == "__main__":
    from common import D
    rows = read(D/"router_inputs.jsonl")
    if sys.argv[1:] == ["--self-test"]:
        smoke(rows)
    elif len(sys.argv) in (2,3):
        records = read(sys.argv[1])
        asr = {r["id"]:r["words"] for r in records}
        if len(asr) != len(records):
            raise ValueError("Duplicate ASR IDs")
        for r in allocate(rows, asr, float(sys.argv[2]) if len(sys.argv)==3 else .25):
            print(json.dumps(r,sort_keys=True))
    else:
        raise SystemExit("Usage: python policy.py --self-test | python policy.py asr.jsonl [0.25]")
