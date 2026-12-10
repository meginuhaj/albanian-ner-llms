"""Figures for the AINA 2027 paper (page plan): colour-blind-safe blue and
orange that also read in grayscale, sized for the single-column svproc text block
(about 12 cm wide).

Figure 1, accuracy against cost: few-shot micro F1 (mean of 3 pinned runs, bar = lowest to
highest run) against cost per 1,000 test sentences (log scale), one point per model. The
cost frontier joins the models that no cheaper model beats. Fine-tuned XLM-R large and base
are shown as horizontal reference lines (mean over 3 seeds, shaded range), since they have
no per-request API cost.

Figure 2, accuracy against serving precision: gpt-oss 120B, few-shot, reasoning low, the same
model ID on five pinned backends and unpinned. Each of the 3 runs is a dot; the bar is the
mean.

All numbers are read from the prediction files' config blocks; nothing is typed in.
Output: paper/figures/fig_cost_frontier.pdf and fig_precision.pdf (plus .png previews).

Usage, from inside scripts/:  python make_figures.py
"""
import glob, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

P = "../predictions/round2"
OUT = "../paper/figures"
os.makedirs(OUT, exist_ok=True)
# Springer: figure lettering "optimum size 8-12 points". Figures are drawn at the width
# they are printed (0.9 x 12.2 cm text width = 4.32 in), so sizes in the file are sizes on paper.
W = 0.9 * 12.2 / 2.54
# Colours (colour-blind safe pair, checked with a palette validator); shapes and line styles
# carry the same distinctions, so the figures still read in grayscale print.
NEW, XLMR, OLD = "#257de0", "#f47230", "0.45"
FS = 8  # smallest lettering, in points
plt.rcParams.update({"font.family": "serif", "font.size": FS, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})


def runs(pattern):
    files = sorted(glob.glob(f"{P}/{pattern}_r[123].json"))
    assert len(files) == 3, (pattern, files)
    return [json.load(open(f))["config"] for f in files]


def mean(xs):
    return sum(xs) / len(xs)


# ---- Figure 1: accuracy against cost ------------------------------------------------

MODELS = [  # label, file pattern, earlier model?
    ("Mistral Large 4", "mistrallarge4_fewshot_test_low_mistral-zdr", False),
    ("Gemma 4 31B", "gemma4-31b_fewshot_test_off_deepinfra-fp8", False),
    ("Qwen3.8 27B", "qwen38-27b_fewshot_test_off_deepinfra-fp8", False),
    ("DeepSeek V4 Pro", "deepseekv4pro_fewshot_test_off_deepinfra-fp8", False),
    ("gpt-oss-120b", "gptoss120b_fewshot_test_low_deepinfra-bf16", False),
    ("gpt-oss-120b (high)", "gptoss120b_fewshot_test_high_deepinfra-bf16", False),
    ("gpt-oss-20b", "gptoss20b_fewshot_test_low_deepinfra-bf16", False),
    ("Mistral Small 3.2", "mistralsmall32_fewshot_test_none_deepinfra-fp8", True),
    ("Qwen2.5 72B", "qwen25-72b_fewshot_test_none_deepinfra-fp8", True),
    ("Llama 3.1 8B", "llama31-8b_fewshot_test_none_deepinfra-fp8", True),
]
pts = []
for label, pat, old in MODELS:
    c = runs(pat)
    f1 = [x["micro_f1"] for x in c]
    pts.append({"label": label, "old": old, "cost": mean([x["cost_per_1000_sentences_usd"] for x in c]),
                "f1": mean(f1), "lo": min(f1), "hi": max(f1)})


def xlmr(size):
    f1 = [json.load(open(f))["config"]["micro_f1"] for f in sorted(glob.glob(f"{P}/xlmr/xlmr-{size}_seed[123].json"))]
    assert len(f1) == 3, size
    return mean(f1), min(f1), max(f1)


YMIN, YMAX = 0.62, 0.86  # models below YMIN (Llama 3.1 8B) are drawn on the bottom edge
fig, ax = plt.subplots(figsize=(W, 2.85))
(lm, llo, lhi), (bm, blo, bhi) = xlmr("large"), xlmr("base")
ax.axhspan(llo, lhi, color=XLMR, alpha=0.13, zorder=0, lw=0,
           label="XLM-R large, seed range")  # range of the 3 large seeds
ax.axhline(lm, color=XLMR, ls="--", lw=0.9, zorder=1, label="XLM-R large")
ax.axhline(bm, color=XLMR, ls=":", lw=1.0, zorder=1, label="XLM-R base")

for p in pts:
    col = OLD if p["old"] else NEW
    if p["f1"] < YMIN:  # off scale (Llama 3.1 8B): named in the caption; frontier runs off the bottom
        continue
    ax.errorbar(p["cost"], p["f1"], yerr=[[p["f1"] - p["lo"]], [p["hi"] - p["f1"]]], fmt="none",
                ecolor=col, elinewidth=0.6, capsize=0, zorder=2)
    ax.plot(p["cost"], p["f1"], marker="o" if not p["old"] else "s", ms=4.5,
            mfc=NEW if not p["old"] else "white", mec=col, mew=0.8, ls="none", zorder=3)

# cost frontier: sort by cost, keep each model that beats every cheaper one
front, best = [], -1
for p in sorted(pts, key=lambda q: q["cost"]):
    if p["f1"] > best:
        front.append(p)
        best = p["f1"]
ax.plot([p["cost"] for p in front], [p["f1"] for p in front], color="0.25", lw=0.8, zorder=2,
        label="cost frontier")

OFFSET = {  # label placement (points), set by eye after rendering
    "Mistral Large 4": (-5, 5, "right"), "Gemma 4 31B": (-5, 4, "right"), "Qwen3.8 27B": (5, -7, "left"),
    "DeepSeek V4 Pro": (5, -6, "left"), "gpt-oss-120b": (5, -4, "left"), "gpt-oss-120b (high)": (5, -6, "left"),
    "gpt-oss-20b": (5, -9, "left"), "Mistral Small 3.2": (5, 1, "left"), "Qwen2.5 72B": (5, 0, "left"),
}
for p in pts:
    if p["f1"] < YMIN:
        continue
    dx, dy, ha = OFFSET[p["label"]]
    ax.annotate(p["label"], (p["cost"], p["f1"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=FS, ha=ha, va="center", zorder=5)
ax.set_ylim(YMIN, YMAX)
ax.set_xlim(0.03, 6.5)

ax.set_xscale("log")
# plain dollar ticks instead of 10^x (the exponents would print below 8 pt)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Cost per 1,000 test sentences (USD, log scale)")
ax.set_ylabel("Micro F1, few-shot")
ax.grid(True, which="major", color="0.88", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.plot([], [], marker="o", ms=4, mfc=NEW, mec=NEW, ls="none", label="2025–26 models")
ax.plot([], [], marker="s", ms=4, mfc="white", mec=OLD, ls="none", label="earlier models")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=FS,
           frameon=False, handletextpad=0.4, handlelength=2.0, columnspacing=1.0,
           borderaxespad=0.1)
fig.tight_layout(pad=0.3, rect=(0, 0.13, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_cost_frontier.{ext}", dpi=300)
plt.close(fig)

# ---- Figure 2: accuracy against serving precision -----------------------------------

BACKENDS = [  # label, pattern
    ("DeepInfra\nbf16", "gptoss120b_fewshot_test_low_deepinfra-bf16"),
    ("Cerebras\nfp16", "gptoss120b_fewshot_test_low_cerebras-fp16"),
    ("CoreWeave\nfp4", "gptoss120b_fewshot_test_low_coreweave-fp4"),
    ("Nebius\nfp4", "gptoss120b_fewshot_test_low_nebius-fp4"),
    ("Venice\nint4", "gptoss120b_fewshot_test_low_venice-int4"),  # 15 invalid answers (logs)
    ("unpinned", "gptoss120b_fewshot_test_low_unpinned"),
]
# Drawn on a wide F1 scale, with Gemma 4 and XLM-R large as reference lines, so the spread
# across backends is seen against the differences between models. Invalid answers (JSON
# failures) are counted per backend from the same config blocks.
fig, ax = plt.subplots(figsize=(W, 1.95))
gemma = mean([x["micro_f1"] for x in runs("gemma4-31b_fewshot_test_off_deepinfra-fp8")])
for y, name, ls in ((gemma, "Gemma 4 31B", "-"), (lm, "XLM-R large", "--")):
    ax.axhline(y, color=XLMR if name.startswith("XLM") else NEW, lw=0.8, ls=ls, zorder=1)
    ax.annotate(f"{name} ({y:.3f})", (len(BACKENDS) - 0.5, y), xytext=(-2, 3),
                textcoords="offset points", ha="right", va="bottom", fontsize=FS)
for i, (label, pat) in enumerate(BACKENDS):
    c = runs(pat)
    f1 = [x["micro_f1"] for x in c]
    ax.plot([i - 0.2, i + 0.2], [mean(f1)] * 2, color="black", lw=1.2, zorder=3)
    ax.plot([i] * 3, f1, marker="o", ms=3.2, mfc="white", mec=NEW, mew=0.8, ls="none", zorder=4)
    bad = sum(x["json_failures"] for x in c)
    if bad:
        ax.annotate(f"{bad} invalid", (i, min(f1)), xytext=(0, -5), textcoords="offset points",
                    ha="center", va="top", fontsize=FS)
ax.axvline(len(BACKENDS) - 1.5, color="0.7", lw=0.5, ls=":")
ax.set_xticks(range(len(BACKENDS)))
ax.set_xticklabels([b[0] for b in BACKENDS], fontsize=FS)
ax.set_xlim(-0.5, len(BACKENDS) - 0.5)
ax.set_ylim(0.68, 0.86)
ax.set_ylabel("Micro F1, few-shot")
ax.grid(True, axis="y", color="0.88", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_precision.{ext}", dpi=300)
plt.close(fig)

for p in sorted(pts, key=lambda q: q["cost"]):
    print(f"{p['label']:22s} cost/1k {p['cost']:.3f}  F1 {p['f1']:.3f}  {'frontier' if p in front else ''}")
print("XLM-R large", [round(v, 3) for v in xlmr("large")], "base", [round(v, 3) for v in xlmr("base")])
print("wrote", OUT)
