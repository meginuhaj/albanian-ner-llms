"""Compare raw outputs of two prediction files sentence by sentence.

  python compare_raw.py <a.json> <b.json>
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")


def recs(p):
    d = json.load(open(p, encoding="utf-8"))
    r = d.get("records", d) if isinstance(d, dict) else d
    return {x["idx"]: x for x in r}


a, b = recs(sys.argv[1]), recs(sys.argv[2])
common = sorted(set(a) & set(b))
same = sum((a[i].get("raw") or "").strip() == (b[i].get("raw") or "").strip() for i in common)
print(f"{len(common)} sentences, identical raw output: {same}")
for name, r in (("A", a), ("B", b)):
    toks = [x.get("completion_tokens") or 0 for x in r.values()]
    print(name, "mean completion tokens", round(sum(toks) / max(1, len(toks)), 1))
for i in common[:4]:
    print("---", i)
    print("A:", (a[i].get("raw") or "")[:220].replace("\n", " "))
    print("B:", (b[i].get("raw") or "")[:220].replace("\n", " "))
