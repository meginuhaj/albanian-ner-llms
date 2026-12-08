"""Error types, per-type F1 and seen/unseen recall for the AINA 2027 paper.

No API calls: reads saved predictions only. Every number is the mean over a configuration's
3 runs (or 3 seeds); single-run configurations from the earlier study enter as one run.

Error types, per gold entity (as in analyze_error_taxonomy.py): correct (same span and
type), wrong type (same span), wrong boundary (overlaps a predicted span), missed (no
overlap). Each gold entity is matched to at most one predicted span (exact, else same
span, else the first overlapping one); every predicted span left unmatched is counted as
"hallucinated", reported in the paper as spurious (Table 2). This includes extra fragments
that overlap a gold entity already matched, not only spans that overlap no gold entity
(corrected 7 Dec; the numbers were always computed this way).
Entities are read from BIO tags the way seqeval does (a dangling I-X starts a new entity),
so the gold total is 584, as in every F1 here.

Seen and unseen: a test entity is "seen" when exactly the same text, with the same
capitalisation, is annotated as an entity (of any type) somewhere in train or dev; this
gives 245 of 584 (42%), the figure in main.tex. (The older
predictions/test_entity_seen_flags.json ignores capitalisation, giving 253, and misses one
entity; it is not used here.) Recall is reported separately for seen and unseen entities.

Output: logs/round2/errors_round2.txt and predictions/round2/errors_round2.json.
Usage, from inside scripts/:  python analyze_round2_errors.py
"""
import glob, json, os
from collections import Counter

from seqeval.metrics import classification_report, f1_score

P2 = "../predictions/round2"
OUTCOMES = ("correct", "wrong type", "wrong boundary", "missed")
TYPES = ("PER", "LOC", "ORG", "MISC")


def read_conll(path):
    out, toks, tags = [], [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            if toks:
                out.append((toks, tags))
                toks, tags = [], []
        else:
            parts = line.split()
            toks.append(parts[0])
            tags.append(parts[-1])
    if toks:
        out.append((toks, tags))
    return out


def spans(tags):
    out, start, et = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O":
            if start is not None:
                out.append((start, i, et))
            start, et = None, None
        elif t.startswith("B-"):
            if start is not None:
                out.append((start, i, et))
            start, et = i, t[2:]
        else:
            if start is not None and et == t[2:]:
                continue
            if start is not None:
                out.append((start, i, et))
            start, et = i, t[2:]
    return out


TEST = read_conll("../data/test.txt")
POOL = read_conll("../data/train.txt") + read_conll("../data/dev.txt")
KNOWN = {" ".join(toks[s:e]) for toks, tags in POOL for s, e, _ in spans(tags)}
SEEN = {(i, s, e): " ".join(toks[s:e]) in KNOWN for i, (toks, tags) in enumerate(TEST) for s, e, _ in spans(tags)}
N_GOLD = len(SEEN)
N_SEEN = sum(SEEN.values())
assert N_GOLD == 584 and N_SEEN == 245, (N_GOLD, N_SEEN)


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def analyse_run(gold, pred):
    assert [g for g in gold] == [t for _, t in TEST], "gold does not match data/test.txt"
    out = Counter()
    by_type = {t: Counter() for t in TYPES}
    for i, (g, p) in enumerate(zip(gold, pred)):
        gs, ps, used = spans(g), spans(p), set()
        for sp in gs:
            exact = [j for j, q in enumerate(ps) if q == sp]
            same = [j for j, q in enumerate(ps) if q[:2] == sp[:2]]
            over = [j for j, q in enumerate(ps) if overlaps(q, sp)]
            o = "correct" if exact else "wrong type" if same else "wrong boundary" if over else "missed"
            j = (exact or same or over or [None])[0]
            if j is not None:
                used.add(j)
            out[o] += 1
            by_type[sp[2]][o] += 1
            key = "seen" if SEEN[(i, sp[0], sp[1])] else "unseen"
            out[f"{key}_correct"] += o == "correct"
        out["hallucinated"] += sum(1 for j in range(len(ps)) if j not in used)
    rep = classification_report(gold, pred, output_dict=True, zero_division=0)
    return {"counts": out, "by_type": by_type, "type_f1": {t: rep[t]["f1-score"] for t in TYPES},
            "micro_f1": f1_score(gold, pred, average="micro", zero_division=0)}


def system(label, files):
    assert files, label
    runs = [analyse_run(**{k: json.load(open(f))[k] for k in ("gold", "pred")}) for f in files]
    n = len(runs)
    mean = lambda f: sum(f(r) for r in runs) / n
    res = {"label": label, "runs": n, "micro_f1": round(mean(lambda r: r["micro_f1"]), 6)}
    for o in OUTCOMES + ("hallucinated",):
        res[o] = round(mean(lambda r: r["counts"][o]), 1)
    res["recall_seen"] = round(mean(lambda r: r["counts"]["seen_correct"]) / N_SEEN, 6)
    res["recall_unseen"] = round(mean(lambda r: r["counts"]["unseen_correct"]) / (N_GOLD - N_SEEN), 6)
    res["type_f1"] = {t: round(mean(lambda r: r["type_f1"][t]), 6) for t in TYPES}
    res["misc_outcomes"] = {o: round(mean(lambda r: r["by_type"]["MISC"][o]), 1) for o in OUTCOMES}
    return res


def g3(pat):
    files = sorted(glob.glob(f"{P2}/{pat}_r[123].json"))
    assert len(files) == 3, pat
    return files


SYSTEMS = [
    ("Mistral Large 4 FS", g3("mistrallarge4_fewshot_test_low_mistral-zdr")),
    ("Gemma 4 31B FS", g3("gemma4-31b_fewshot_test_off_deepinfra-fp8")),
    ("Qwen 3.8 27B FS", g3("qwen38-27b_fewshot_test_off_deepinfra-fp8")),
    ("DeepSeek V4 Pro FS", g3("deepseekv4pro_fewshot_test_off_deepinfra-fp8")),
    ("gpt-oss 120B FS low", g3("gptoss120b_fewshot_test_low_deepinfra-bf16")),
    ("gpt-oss 120B FS high", g3("gptoss120b_fewshot_test_high_deepinfra-bf16")),
    ("gpt-oss 20B FS", g3("gptoss20b_fewshot_test_low_deepinfra-bf16")),
    ("Mistral Large 4 ZS", g3("mistrallarge4_zeroshot_test_low_mistral-zdr")),
    ("Gemma 4 31B ZS", g3("gemma4-31b_zeroshot_test_off_deepinfra-fp8")),
    ("Mistral Small 3.2 FS", g3("mistralsmall32_fewshot_test_none_deepinfra-fp8")),
    ("Qwen 2.5 72B FS", g3("qwen25-72b_fewshot_test_none_deepinfra-fp8")),
    ("Llama 3.1 8B FS", g3("llama31-8b_fewshot_test_none_deepinfra-fp8")),
    ("Hermes 3 405B FS (earlier)", ["../predictions/step4_predictions/preds_fewshot_llama405b.json"]),
    ("XLM-R large (3 seeds)", sorted(glob.glob(f"{P2}/xlmr/xlmr-large_seed[123].json"))),
    ("XLM-R base (3 seeds)", sorted(glob.glob(f"{P2}/xlmr/xlmr-base_seed[123].json"))),
]

results = [system(l, f) for l, f in SYSTEMS]
L = [__doc__.split("\n")[0], f"Gold entities {N_GOLD}; seen in train/dev {N_SEEN} ({N_SEEN / N_GOLD:.0%}), "
     f"unseen {N_GOLD - N_SEEN}. Means over runs/seeds.", ""]
L.append(f"{'System':28s} {'F1':>6s} {'corr':>6s} {'type':>5s} {'bound':>6s} {'miss':>5s} {'hall':>5s} "
         f"{'R seen':>7s} {'R unseen':>8s}  {'PER':>5s} {'LOC':>5s} {'ORG':>5s} {'MISC':>5s}")
for r in results:
    L.append(f"{r['label']:28s} {r['micro_f1']:6.3f} {r['correct']:6.1f} {r['wrong type']:5.1f} "
             f"{r['wrong boundary']:6.1f} {r['missed']:5.1f} {r['hallucinated']:5.1f} {r['recall_seen']:7.3f} "
             f"{r['recall_unseen']:8.3f}  " + " ".join(f"{r['type_f1'][t]:5.3f}" for t in TYPES))
L += ["", "MISC entities (177): mean outcomes"]
for r in results:
    m = r["misc_outcomes"]
    L.append(f"  {r['label']:28s} " + "  ".join(f"{o} {m[o]:5.1f}" for o in OUTCOMES))
os.makedirs("../logs/round2", exist_ok=True)
open("../logs/round2/errors_round2.txt", "w").write("\n".join(L) + "\n")
json.dump(results, open(f"{P2}/errors_round2.json", "w"), indent=1)
print("\n".join(L))
