"""Paired bootstrap for the LoRA fine-tuning comparisons (Together AI, 5 Dec 2026).

Same method as bootstrap_round2.py: resample the 300 test sentences with replacement,
2,000 times, seed 42, entity-level micro F1 (seqeval exact match), 95% percentile interval.
Each configuration has 3 runs; the main test compares run means on the same resamples,
and "pairs" counts how many of the 9 run-by-run comparisons are significant.

Comparisons:
  - fine-tuned against base on the same provider (Together), per model and prompt mode;
  - Together base against the OpenRouter base runs (does the provider matter?);
  - fine-tuned Gemma against the best prompted models.

Output: logs/round2/bootstrap_finetune.txt and predictions/round2/bootstrap_finetune.json.
Usage, from inside scripts/:  python bootstrap_finetune.py
"""
import glob
import json
import os
import sys

import numpy as np
from seqeval.metrics import f1_score

N, SEED = 2000, 42
P2 = "../predictions/round2"


def spans(tags):  # as in bootstrap_round2.py (seqeval's reading of BIO)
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
        self.c = np.array([tp, npred, ngold], dtype=np.int64)
        tp_, np_, ng_ = self.c.sum(axis=1)
        self.f1 = 0.0 if tp_ == 0 else 2 * tp_ / (np_ + ng_)
        ref = f1_score(gold, pred, average="micro", zero_division=0)
        assert abs(self.f1 - ref) < 1e-9, (label, self.f1, ref)


def grp(label, pattern):
    files = sorted(glob.glob(f"{P2}/{pattern}_r[123].json"))
    assert len(files) == 3, (pattern, files)
    runs = []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        bad = [r for r in d.get("records", []) if r.get("error") or r.get("finish_reason") == "length"]
        assert not bad, (f, len(bad))  # only complete, untruncated runs are tested
        runs.append(Run(f"{label} [{os.path.basename(f)}]", d["gold"], d["pred"]))
    return label, runs


IDX = np.random.default_rng(SEED).integers(0, 300, size=(N, 300))


def dist(run):
    tp = run.c[0][IDX].sum(axis=1)
    den = run.c[1][IDX].sum(axis=1) + run.c[2][IDX].sum(axis=1)
    return np.where(tp == 0, 0.0, 2 * tp / np.maximum(den, 1))


def compare(a, b):
    (la, ra), (lb, rb) = a, b
    assert all(r.gold == ra[0].gold for r in ra + rb), f"gold mismatch: {la} vs {lb}"
    diff = np.mean([dist(r) for r in ra], axis=0) - np.mean([dist(r) for r in rb], axis=0)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    sig = sum(bool(np.percentile(dist(x) - dist(y), 2.5) > 0 or np.percentile(dist(x) - dist(y), 97.5) < 0)
              for x in ra for y in rb)
    am, bm = np.mean([r.f1 for r in ra]), np.mean([r.f1 for r in rb])
    return {"a": la, "b": lb, "a_mean": round(float(am), 4), "b_mean": round(float(bm), 4),
            "diff": round(float(am - bm), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
            "significant": bool(lo > 0 or hi < 0), "pairs_significant": f"{sig}/{len(ra) * len(rb)}"}


S = {}
for key, label, pat in [
    ("g_ft_zs", "Gemma 4 31B fine-tuned zero-shot", "gemma4-31b-ft_zeroshot_test_off_together-dedicated"),
    ("g_ft_fs", "Gemma 4 31B fine-tuned few-shot", "gemma4-31b-ft_fewshot_test_off_together-dedicated"),
    ("g_tb_zs", "Gemma 4 31B Together base zero-shot", "gemma4-31b-tgbase_zeroshot_test_off_together-dedicated"),
    ("g_tb_fs", "Gemma 4 31B Together base few-shot", "gemma4-31b-tgbase_fewshot_test_off_together-dedicated"),
    ("g_bf_zs", "Gemma 4 31B matched BF16 base zero-shot", "gemma4-31b-tgbf16_zeroshot_test_off_together-dedicated"),
    ("g_bf_fs", "Gemma 4 31B matched BF16 base few-shot", "gemma4-31b-tgbf16_fewshot_test_off_together-dedicated"),
    ("g_or_zs", "Gemma 4 31B OpenRouter zero-shot", "gemma4-31b_zeroshot_test_off_deepinfra-fp8"),
    ("g_or_fs", "Gemma 4 31B OpenRouter few-shot", "gemma4-31b_fewshot_test_off_deepinfra-fp8"),
    ("o120_ft_zs", "gpt-oss 120B fine-tuned zero-shot", "gptoss120b-ft_zeroshot_test_low_together-dedicated"),
    ("o120_ft_fs", "gpt-oss 120B fine-tuned few-shot", "gptoss120b-ft_fewshot_test_low_together-dedicated"),
    ("o120_tb_zs", "gpt-oss 120B Together base zero-shot", "gptoss120b-tgbase_zeroshot_test_low_together-serverless"),
    ("o120_tb_fs", "gpt-oss 120B Together base few-shot", "gptoss120b-tgbase_fewshot_test_low_together-serverless"),
    ("o120_or_zs", "gpt-oss 120B OpenRouter zero-shot", "gptoss120b_zeroshot_test_low_deepinfra-bf16"),
    ("o120_or_fs", "gpt-oss 120B OpenRouter few-shot", "gptoss120b_fewshot_test_low_deepinfra-bf16"),
    ("o20_ft_zs", "gpt-oss 20B fine-tuned zero-shot", "gptoss20b-ft_zeroshot_test_low_together-dedicated"),
    ("o20_ft_fs", "gpt-oss 20B fine-tuned few-shot", "gptoss20b-ft_fewshot_test_low_together-dedicated"),
    ("o20_tb_zs", "gpt-oss 20B Together base zero-shot", "gptoss20b-tgbase_zeroshot_test_low_together-dedicated"),
    ("o20_tb_fs", "gpt-oss 20B Together base few-shot", "gptoss20b-tgbase_fewshot_test_low_together-dedicated"),
    ("o20_or_zs", "gpt-oss 20B OpenRouter zero-shot", "gptoss20b_zeroshot_test_low_deepinfra-bf16"),
    ("o20_or_fs", "gpt-oss 20B OpenRouter few-shot", "gptoss20b_fewshot_test_low_deepinfra-bf16"),
    ("mistral4_fs", "Mistral Large 4 few-shot", "mistrallarge4_fewshot_test_low_mistral-zdr"),
    ("qwen38_fs", "Qwen 3.8 27B few-shot", "qwen38-27b_fewshot_test_off_deepinfra-fp8"),
]:
    S[key] = grp(label, pat)

SECTIONS = [
    ("Gemma fine-tuned against its exact base (same BF16 build, same GPU config)",
     [("g_ft_zs", "g_bf_zs"), ("g_ft_fs", "g_bf_fs"), ("g_ft_zs", "g_bf_fs")]),
    ("Gemma serving precision: Together BF16 base against Together FP8 base",
     [("g_bf_zs", "g_tb_zs"), ("g_bf_fs", "g_tb_fs")]),
    ("Fine-tuned against base, same provider (Together; Gemma base here is the FP8 build)",
     [(f"{m}_ft_{p}", f"{m}_tb_{p}") for m in ("g", "o120", "o20") for p in ("zs", "fs")]),
    ("Fine-tuned few-shot against fine-tuned zero-shot",
     [(f"{m}_ft_fs", f"{m}_ft_zs") for m in ("g", "o120", "o20")]),
    ("Fine-tuned zero-shot against base few-shot (training data vs 5 retrieved examples)",
     [(f"{m}_ft_zs", f"{m}_tb_fs") for m in ("g", "o120", "o20")]),
    ("Provider: Together base against OpenRouter base",
     [(f"{m}_tb_{p}", f"{m}_or_{p}") for m in ("g", "o120", "o20") for p in ("zs", "fs")]),
    ("Fine-tuned Gemma against the best prompted models",
     [("g_ft_fs", "mistral4_fs"), ("g_ft_fs", "g_or_fs"), ("g_ft_fs", "qwen38_fs")]),
]

sys.stdout.reconfigure(encoding="utf-8")
lines = [__doc__.split("\n")[0], f"{N} resamples, seed {SEED}. * = 95% CI excludes 0. "
         "Pairs = run-by-run comparisons significant / total.", ""]
out = {"resamples": N, "seed": SEED, "sections": {}}
for title, comps in SECTIONS:
    lines.append(f"== {title}")
    res = []
    for a, b in comps:
        r = compare(S[a], S[b])
        res.append(r)
        lines.append(f"  {r['a']:38s} {r['a_mean']:.3f}  vs  {r['b']:38s} {r['b_mean']:.3f}   "
                     f"diff {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]{'*' if r['significant'] else ' '}"
                     f"   pairs {r['pairs_significant']}")
    out["sections"][title] = res
    lines.append("")
open("../logs/round2/bootstrap_finetune.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(out, open(f"{P2}/bootstrap_finetune.json", "w"), indent=1)
print("\n".join(lines))
