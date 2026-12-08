"""Paired bootstrap for every comparison the AINA 2027 paper reports.

Method, as in the earlier study: resample the 300 test sentences with replacement, 2,000
times, seed 42, and recompute entity-level micro F1 (seqeval's exact-match convention).
A difference is significant when its 95% percentile interval excludes 0.

Most configurations here have 3 runs (or 3 seeds). For a comparison A vs B:
  - main test: the mean F1 of A's runs minus the mean F1 of B's runs, recomputed on each
    resample (the same resampled sentences for every run);
  - robustness: each of A's runs against each of B's runs separately (up to 9 pairs),
    counting how many pairs are significant. This is the "x / 9" of the 4 Dec recheck.
Configurations with a single run (the earlier study's unpinned runs) enter as one run.

Speed: F1 is computed from per-sentence counts of true positives, predicted entities and
gold entities, so a resample is a sum over sentences instead of a seqeval call. Entities
are read from BIO tags the way seqeval does (a dangling I-X starts a new entity), and the
script checks that every run's point F1 equals seqeval's before testing anything.

Output: logs/round2/bootstrap_round2.txt and predictions/round2/bootstrap_round2.json.
Usage, from inside scripts/:  python bootstrap_round2.py
"""
import glob, json, os

import numpy as np
from seqeval.metrics import f1_score

N, SEED = 2000, 42
P2 = "../predictions/round2"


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


class Run:
    def __init__(self, label, gold, pred):
        assert len(gold) == len(pred) == 300, (label, len(gold), len(pred))
        self.label, self.gold = label, gold
        tp, npred, ngold = [], [], []
        for g, p in zip(gold, pred):
            gs, ps = set(spans(g)), set(spans(p))
            tp.append(len(gs & ps)), npred.append(len(ps)), ngold.append(len(gs))
        self.c = np.array([tp, npred, ngold], dtype=np.int64)  # 3 x 300
        self.f1 = self.score(np.arange(300))
        ref = f1_score(gold, pred, average="micro", zero_division=0)
        assert abs(self.f1 - ref) < 1e-9, (label, self.f1, ref)

    def score(self, idx):
        tp, npred, ngold = self.c[:, idx].sum(axis=1)
        return 0.0 if tp == 0 else 2 * tp / (npred + ngold)


def load_runs(label, files):
    runs = []
    for f in files:
        d = json.load(open(f))
        runs.append(Run(f"{label} [{os.path.basename(f)}]", d["gold"], d["pred"]))
    assert runs, label
    return runs


def grp(label, pattern):
    files = sorted(glob.glob(f"{P2}/{pattern}_r[123].json"))
    assert len(files) == 3, (pattern, files)
    return label, load_runs(label, files)


def seeds(label, size):
    files = sorted(glob.glob(f"{P2}/xlmr/xlmr-{size}_seed[123].json"))
    assert len(files) == 3, (size, files)
    return label, load_runs(label, files)


def single(label, path):
    return label, load_runs(label, [path])


RNG = np.random.default_rng(SEED)
IDX = RNG.integers(0, 300, size=(N, 300))


def dist(run):
    tp = run.c[0][IDX].sum(axis=1)
    den = run.c[1][IDX].sum(axis=1) + run.c[2][IDX].sum(axis=1)
    return np.where(tp == 0, 0.0, 2 * tp / np.maximum(den, 1))


def compare(a, b):
    (la, ra), (lb, rb) = a, b
    gold0 = ra[0].gold
    assert all(r.gold == gold0 for r in ra + rb), f"gold mismatch: {la} vs {lb}"
    da = np.mean([dist(r) for r in ra], axis=0)
    db = np.mean([dist(r) for r in rb], axis=0)
    diff = da - db
    lo, hi = np.percentile(diff, [2.5, 97.5])
    point = np.mean([r.f1 for r in ra]) - np.mean([r.f1 for r in rb])
    pairs, sig = [], 0
    for x in ra:
        for y in rb:
            d = dist(x) - dist(y)
            plo, phi = np.percentile(d, [2.5, 97.5])
            pairs.append(round(x.f1 - y.f1, 4))
            sig += plo > 0 or phi < 0
    return {"a": la, "b": lb, "a_mean": round(float(np.mean([r.f1 for r in ra])), 4),
            "b_mean": round(float(np.mean([r.f1 for r in rb])), 4), "diff": round(float(point), 4),
            "ci": [round(float(lo), 4), round(float(hi), 4)], "significant": bool(lo > 0 or hi < 0),
            "pairs_significant": f"{sig}/{len(pairs)}", "pair_diff_range": [min(pairs), max(pairs)]}


# ---- Systems ---------------------------------------------------------------------------

S = {}
for key, label, pat in [
    ("mistral4_fs", "Mistral Large 4 few-shot", "mistrallarge4_fewshot_test_low_mistral-zdr"),
    ("mistral4_zs", "Mistral Large 4 zero-shot", "mistrallarge4_zeroshot_test_low_mistral-zdr"),
    ("gemma4_fs", "Gemma 4 31B few-shot", "gemma4-31b_fewshot_test_off_deepinfra-fp8"),
    ("gemma4_zs", "Gemma 4 31B zero-shot", "gemma4-31b_zeroshot_test_off_deepinfra-fp8"),
    ("qwen38_fs", "Qwen 3.8 27B few-shot", "qwen38-27b_fewshot_test_off_deepinfra-fp8"),
    ("qwen38_zs", "Qwen 3.8 27B zero-shot", "qwen38-27b_zeroshot_test_off_deepinfra-fp8"),
    ("dsv4_fs", "DeepSeek V4 Pro few-shot", "deepseekv4pro_fewshot_test_off_deepinfra-fp8"),
    ("dsv4_zs", "DeepSeek V4 Pro zero-shot", "deepseekv4pro_zeroshot_test_off_deepinfra-fp8"),
    ("oss120_fs", "gpt-oss 120B few-shot (low)", "gptoss120b_fewshot_test_low_deepinfra-bf16"),
    ("oss120_zs", "gpt-oss 120B zero-shot (low)", "gptoss120b_zeroshot_test_low_deepinfra-bf16"),
    ("oss120_high", "gpt-oss 120B few-shot (high)", "gptoss120b_fewshot_test_high_deepinfra-bf16"),
    ("oss20_fs", "gpt-oss 20B few-shot", "gptoss20b_fewshot_test_low_deepinfra-bf16"),
    ("oss20_zs", "gpt-oss 20B zero-shot", "gptoss20b_zeroshot_test_low_deepinfra-bf16"),
    ("mss_fs", "Mistral Small 3.2 few-shot (pinned)", "mistralsmall32_fewshot_test_none_deepinfra-fp8"),
    ("mss_zs", "Mistral Small 3.2 zero-shot (pinned)", "mistralsmall32_zeroshot_test_none_deepinfra-fp8"),
    ("q72_fs", "Qwen 2.5 72B few-shot (pinned)", "qwen25-72b_fewshot_test_none_deepinfra-fp8"),
    ("q72_zs", "Qwen 2.5 72B zero-shot (pinned)", "qwen25-72b_zeroshot_test_none_deepinfra-fp8"),
    ("l8_fs", "Llama 3.1 8B few-shot (pinned)", "llama31-8b_fewshot_test_none_deepinfra-fp8"),
    ("l8_zs", "Llama 3.1 8B zero-shot (pinned)", "llama31-8b_zeroshot_test_none_deepinfra-fp8"),
    ("cerebras", "gpt-oss 120B cerebras/fp16", "gptoss120b_fewshot_test_low_cerebras-fp16"),
    ("coreweave", "gpt-oss 120B coreweave/fp4", "gptoss120b_fewshot_test_low_coreweave-fp4"),
    ("nebius", "gpt-oss 120B nebius/fp4", "gptoss120b_fewshot_test_low_nebius-fp4"),
    ("venice", "gpt-oss 120B venice/int4", "gptoss120b_fewshot_test_low_venice-int4"),
    ("oss120_unp", "gpt-oss 120B few-shot unpinned", "gptoss120b_fewshot_test_low_unpinned"),
    ("gemma4_unp", "Gemma 4 31B few-shot unpinned", "gemma4-31b_fewshot_test_off_unpinned"),
    ("dsv4_unp", "DeepSeek V4 Pro few-shot unpinned", "deepseekv4pro_fewshot_test_off_unpinned"),
]:
    S[key] = grp(label, pat)
S["xlmr_base"] = seeds("XLM-R base (3 seeds)", "base")
S["xlmr_large"] = seeds("XLM-R large (3 seeds)", "large")
OLD = "../predictions"
S["hermes_fs_old"] = single("Hermes 3 405B few-shot (earlier, unpinned)", f"{OLD}/step4_predictions/preds_fewshot_llama405b.json")
S["hermes_zs_old"] = single("Hermes 3 405B zero-shot (earlier, unpinned)", f"{OLD}/step4_predictions/preds_llama405b.json")
S["mss_fs_old"] = single("Mistral Small 3.2 few-shot (earlier, unpinned)", f"{OLD}/step4_predictions/preds_fewshot_mistral24b.json")
S["mss_zs_old"] = single("Mistral Small 3.2 zero-shot (earlier, unpinned)", f"{OLD}/step4_predictions/preds_mistral24b.json")
S["q72_fs_old"] = single("Qwen 2.5 72B few-shot (earlier, unpinned)", f"{OLD}/step4_predictions/preds_fewshot_qwen72b.json")
S["q72_zs_old"] = single("Qwen 2.5 72B zero-shot (earlier, unpinned)", f"{OLD}/step4_predictions/preds_qwen72b.json")
S["l8_fs_old"] = single("Llama 3.1 8B few-shot (earlier)", f"{OLD}/fewshot_predictions.json")
S["xlmr_old"] = single("XLM-R base, seed 42 (earlier)", f"{OLD}/step1_predictions/preds_xlmr.json")

TOP4 = ["mistral4_fs", "gemma4_fs", "qwen38_fs", "dsv4_fs"]
SECTIONS = [
    ("Few-shot against zero-shot, per model (RQ2)",
     [(f, z) for f, z in [("mistral4_fs", "mistral4_zs"), ("gemma4_fs", "gemma4_zs"), ("qwen38_fs", "qwen38_zs"),
                          ("dsv4_fs", "dsv4_zs"), ("oss120_fs", "oss120_zs"), ("oss20_fs", "oss20_zs"),
                          ("mss_fs", "mss_zs"), ("q72_fs", "q72_zs"), ("l8_fs", "l8_zs")]]),
    ("Top four few-shot models, all pairs (RQ1)",
     [(TOP4[i], TOP4[j]) for i in range(4) for j in range(i + 1, 4)]),
    ("Zero-shot leaders", [("mistral4_zs", "gemma4_zs"), ("gemma4_zs", "qwen38_zs")]),
    ("New models against the best earlier model (RQ1)",
     [(k, "hermes_fs_old") for k in TOP4 + ["oss120_fs", "oss20_fs"]]),
    ("LLMs against fine-tuned XLM-R (RQ2)",
     [(k, "xlmr_large") for k in TOP4 + ["oss120_fs", "oss120_high"]]
     + [(k, "xlmr_base") for k in TOP4 + ["oss120_fs"]]
     + [("xlmr_large", "xlmr_base"), ("xlmr_base", "xlmr_old")]),
    ("Reasoning effort (RQ3)", [("oss120_high", "oss120_fs")]),
    ("Serving precision against deepinfra/bf16 (RQ5)",
     [(k, "oss120_fs") for k in ("cerebras", "coreweave", "nebius", "venice")]),
    ("Unpinned against pinned (RQ5)",
     [("oss120_unp", "oss120_fs"), ("gemma4_unp", "gemma4_fs"), ("dsv4_unp", "dsv4_fs")]),
    ("Earlier models: pinned reruns against the earlier unpinned runs",
     [("mss_fs", "mss_fs_old"), ("mss_zs", "mss_zs_old"), ("q72_fs", "q72_fs_old"), ("q72_zs", "q72_zs_old"),
      ("l8_fs", "l8_fs_old")]),
]

lines = [__doc__.split("\n")[0], f"{N} resamples, seed {SEED}. * = 95% CI excludes 0. "
         "Pairs = run-by-run comparisons significant / total.", ""]
out = {"resamples": N, "seed": SEED, "sections": {}}
for title, comps in SECTIONS:
    lines.append(f"== {title}")
    res = []
    for a, b in comps:
        r = compare(S[a], S[b])
        res.append(r)
        lines.append(f"  {r['a']:44s} {r['a_mean']:.3f}  vs  {r['b']:44s} {r['b_mean']:.3f}   "
                     f"diff {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]{'*' if r['significant'] else ' '}"
                     f"   pairs {r['pairs_significant']}")
    out["sections"][title] = res
    lines.append("")
os.makedirs("../logs/round2", exist_ok=True)
open("../logs/round2/bootstrap_round2.txt", "w").write("\n".join(lines) + "\n")
json.dump(out, open(f"{P2}/bootstrap_round2.json", "w"), indent=1)
print("\n".join(lines))
