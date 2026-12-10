"""LaTeX tables for the AINA 2027 paper, generated from the saved results (no typed numbers).

Writes three files in paper/tables/, each \\input by main.tex:
  results.tex  main results: zero-shot and few-shot micro F1 (mean and range of 3 runs),
               few-shot macro F1 and cost per 1,000 sentences, for all models and baselines
  repro.tex    gpt-oss 120B on five backends and unpinned, plus unpinned vs pinned for
               Gemma 4 and DeepSeek V4, with bootstrap differences against the pinned bf16 run
  errors.tex   error types, recall on seen and unseen entities, and F1 per entity type
Best values in results.tex and errors.tex are set in bold by bold_best().
Reads predictions/round2/*.json, predictions/round2/bootstrap_round2.json (from
bootstrap_round2.py) and predictions/round2/errors_round2.json (analyze_round2_errors.py).

Usage, from inside scripts/:  python make_tables.py
"""
import glob, json, os

P2 = "../predictions/round2"
OUT = "../paper/tables"
os.makedirs(OUT, exist_ok=True)


def exact(d):
    """A run's config with micro and macro F1 recomputed from gold and pred: the stored
    values are rounded to 4 decimals, and rounding them again to 3 can be off by 0.001
    (fixed 7 Dec: Llama 3.1 8B zero-shot, exactly 0.14150, printed as .141)."""
    from seqeval.metrics import f1_score
    c = dict(d["config"])
    c["micro_f1"] = f1_score(d["gold"], d["pred"], average="micro", zero_division=0)
    c["macro_f1"] = f1_score(d["gold"], d["pred"], average="macro", zero_division=0)
    return c


def runs(pat):
    fs = sorted(glob.glob(f"{P2}/{pat}_r[123].json"))
    assert len(fs) == 3, pat
    return [exact(json.load(open(f))) for f in fs]


def stats(cs, key="micro_f1"):
    v = [c[key] for c in cs]
    return sum(v) / len(v), min(v), max(v)


def f3(x):
    return f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.3f}"


def cell(cs):
    m, lo, hi = stats(cs)
    return f"{f3(m)} {{\\scriptsize({f3(lo)}--{f3(hi)})}}"


def bold_best(rows, best):
    """Bold the best value in each column given by best ({column index: max or min}), ties
    included. Rows with a multicolumn cell (XLM-R in Table 1) are left out of the comparison
    and are asserted not to beat the bolded value."""
    def num(c):
        c = c.strip().rstrip("\\").strip().split(" ")[0]
        return None if c in ("", "---") else float(c)
    data = [i for i, r in enumerate(rows) if "&" in r and "multicolumn" not in r]
    cells = {i: rows[i].split(" & ") for i in data}
    for col, f in best.items():
        vals = [num(cells[i][col]) for i in data]
        b = f(v for v in vals if v is not None)
        for i, v in zip(data, vals):
            if v == b:
                c = cells[i][col]
                lead = c.strip().rstrip("\\").strip().split(" ")[0]
                cells[i][col] = c.replace(lead, f"\\textbf{{{lead}}}", 1)
    for i in data:
        rows[i] = " & ".join(cells[i])
    return rows


def money(x):
    return f"{x:.2f}" if x >= 0.1 else f"{x:.3f}"


BOOT = json.load(open(f"{P2}/bootstrap_round2.json"))["sections"]


def boot(a_label, b_label):
    for sec in BOOT.values():
        for r in sec:
            if r["a"] == a_label and r["b"] == b_label:
                return r
    raise KeyError((a_label, b_label))


# ---- results.tex --------------------------------------------------------------------------
NEW = [("Mistral Large 4", "mistrallarge4", "low_mistral-zdr"), ("Gemma 4 31B", "gemma4-31b", "off_deepinfra-fp8"),
       ("Qwen3.8 27B", "qwen38-27b", "off_deepinfra-fp8"), ("DeepSeek V4 Pro", "deepseekv4pro", "off_deepinfra-fp8"),
       ("gpt-oss-120b", "gptoss120b", "low_deepinfra-bf16"), ("gpt-oss-20b", "gptoss20b", "low_deepinfra-bf16")]
OLD = [("Mistral Small 3.2", "mistralsmall32", "none_deepinfra-fp8"), ("Qwen2.5 72B", "qwen25-72b", "none_deepinfra-fp8"),
       ("Llama 3.1 8B", "llama31-8b", "none_deepinfra-fp8")]
rows = []
for gen, models in (("New", NEW), ("Earlier", OLD)):
    for i, (label, name, suf) in enumerate(models):
        zs, fs = runs(f"{name}_zeroshot_test_{suf}"), runs(f"{name}_fewshot_test_{suf}")
        rows.append(f"{gen if i == 0 else '':8s} & {label} & {cell(zs)} & {cell(fs)} & {f3(stats(fs, 'macro_f1')[0])} "
                    f"& {money(stats(fs, 'cost_per_1000_sentences_usd')[0])} \\\\")
    if gen == "New":
        hi = runs("gptoss120b_fewshot_test_high_deepinfra-bf16")
        rows.append(f"         & gpt-oss-120b (high) & --- & {cell(hi)} & {f3(stats(hi, 'macro_f1')[0])} "
                    f"& {money(stats(hi, 'cost_per_1000_sentences_usd')[0])} \\\\")
    if gen == "New":
        rows.append("\\midrule")
# earlier single runs that can no longer be rerun
from seqeval.metrics import f1_score  # noqa: E402
def single_f1(path, avg="micro"):
    d = json.load(open(path))
    return f1_score(d["gold"], d["pred"], average=avg, zero_division=0)
h_zs = single_f1("../predictions/step4_predictions/preds_llama405b.json")
h_fs = single_f1("../predictions/step4_predictions/preds_fewshot_llama405b.json")
h_fs_ma = single_f1("../predictions/step4_predictions/preds_fewshot_llama405b.json", "macro")
q7_zs = single_f1("../predictions/step4_predictions/preds_qwen7b.json")
q7_fs = single_f1("../predictions/step4_predictions/preds_fewshot_qwen7b.json")
q7_fs_ma = single_f1("../predictions/step4_predictions/preds_fewshot_qwen7b.json", "macro")
rows.append(f"         & Hermes 3 405B\\smash{{$^\\dagger$}} & {f3(h_zs)} & {f3(h_fs)} & {f3(h_fs_ma)} & --- \\\\")
rows.append(f"         & Qwen2.5 7B\\smash{{$^\\dagger$}} & {f3(q7_zs)} & {f3(q7_fs)} & {f3(q7_fs_ma)} & --- \\\\")
rows.append("\\midrule")
for label, size in (("XLM-R large", "large"), ("XLM-R base", "base")):
    cs = [exact(json.load(open(f))) for f in sorted(glob.glob(f"{P2}/xlmr/xlmr-{size}_seed[123].json"))]
    assert len(cs) == 3
    rows.append(f"{'Fine-tuned' if size == 'large' else '':10s} & {label} & \\multicolumn{{2}}{{c}}{{{cell(cs)}}} & {f3(stats(cs, 'macro_f1')[0])} & --- \\\\")
rows = bold_best(rows, {2: max, 3: max, 4: max})
assert all(stats([exact(json.load(open(f))) for f in glob.glob(f"{P2}/xlmr/xlmr-{s}_seed[123].json")], k)[0] < 0.827
           for s in ("large", "base") for k in ("micro_f1", "macro_f1"))  # XLM-R below the bolded values
tex = r"""\begin{table}[t]
\caption{Test results (300 sentences). Micro F1: mean of three pinned runs, range in
parentheses; for XLM-R, mean and range of three seeds. Cost in US dollars per 1,000 sentences,
few-shot. Best value per column in bold. $^\dagger$No longer served; single unpinned run
from our first round.}
\label{tab:results}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{0.9}
\begin{tabular}{@{}llcccr@{}}
\toprule
 & Model & Zero-shot & Few-shot & Macro F1 & Cost \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open(f"{OUT}/results.tex", "w").write(tex)

# ---- repro.tex ----------------------------------------------------------------------------
REPRO = [("DeepInfra", "bf16", "gptoss120b_fewshot_test_low_deepinfra-bf16", None),
         ("Cerebras", "fp16", "gptoss120b_fewshot_test_low_cerebras-fp16", "gpt-oss 120B cerebras/fp16"),
         ("CoreWeave", "fp4", "gptoss120b_fewshot_test_low_coreweave-fp4", "gpt-oss 120B coreweave/fp4"),
         ("Nebius", "fp4", "gptoss120b_fewshot_test_low_nebius-fp4", "gpt-oss 120B nebius/fp4"),
         ("Venice", "int4", "gptoss120b_fewshot_test_low_venice-int4", "gpt-oss 120B venice/int4"),
         ("unpinned", "mixed", "gptoss120b_fewshot_test_low_unpinned", "gpt-oss 120B few-shot unpinned")]
rows = []
for prov, prec, pat, blabel in REPRO:
    cs = runs(pat)
    bad = sum(c.get("json_failures", 0) for c in cs)
    if blabel:
        b = boot(blabel, "gpt-oss 120B few-shot (low)")
        d = f"${b['diff']:+.3f}$ {{\\scriptsize[${b['ci'][0]:+.3f}$, ${b['ci'][1]:+.3f}$]}}"
    else:
        d = "reference"
    rows.append(f"{prov} & {prec} & {cell(cs)} & {d} & {bad} \\\\")
rows.append("\\midrule")
for label, pin, unp, bl, bp in (("Gemma 4 31B", "gemma4-31b_fewshot_test_off_deepinfra-fp8", "gemma4-31b_fewshot_test_off_unpinned",
                                  "Gemma 4 31B few-shot unpinned", "Gemma 4 31B few-shot"),
                                 ("DeepSeek V4 Pro", "deepseekv4pro_fewshot_test_off_deepinfra-fp8",
                                  "deepseekv4pro_fewshot_test_off_unpinned", "DeepSeek V4 Pro few-shot unpinned",
                                  "DeepSeek V4 Pro few-shot")):
    b = boot(bl, bp)
    cs = runs(unp)
    rows.append(f"\\multicolumn{{2}}{{@{{}}l}}{{{label}, unpinned}} & {cell(cs)} & ${b['diff']:+.3f}$ "
                f"{{\\scriptsize[${b['ci'][0]:+.3f}$, ${b['ci'][1]:+.3f}$]}} & "
                f"{sum(c.get('json_failures', 0) for c in cs)} \\\\")
tex = r"""\begin{table}[t]
\caption{Serving: gpt-oss-120b few-shot (low reasoning) on five pinned backends and
unpinned, and unpinned runs of two more models. Difference: mean F1 minus the pinned
reference (DeepInfra bf16, or the model's pinned endpoint), with the 95\% paired-bootstrap
interval. Invalid: answers that were not valid JSON, over three runs.}
\label{tab:repro}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llccr@{}}
\toprule
Backend & Precision & Micro F1 & Difference & Invalid \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open(f"{OUT}/repro.tex", "w").write(tex)

# ---- errors.tex ---------------------------------------------------------------------------
ERR = {r["label"]: r for r in json.load(open(f"{P2}/errors_round2.json"))}
SHOW = [("Mistral Large 4", "Mistral Large 4 FS"), ("Gemma 4 31B", "Gemma 4 31B FS"), ("Qwen3.8 27B", "Qwen 3.8 27B FS"),
        ("DeepSeek V4 Pro", "DeepSeek V4 Pro FS"), ("gpt-oss-120b (high)", "gpt-oss 120B FS high"),
        ("Hermes 3 405B\\smash{$^\\dagger$}", "Hermes 3 405B FS (earlier)"), ("XLM-R large", "XLM-R large (3 seeds)"),
        ("XLM-R base", "XLM-R base (3 seeds)")]
rows = []
for label, key in SHOW:
    r = ERR[key]
    rows.append(f"{label} & {r['correct']:.0f} & {r['wrong type']:.0f} & {r['wrong boundary']:.0f} & {r['missed']:.0f} "
                f"& {r['hallucinated']:.0f} & {f3(r['recall_seen'])} & {f3(r['recall_unseen'])} & "
                + " & ".join(f3(r["type_f1"][t]) for t in ("PER", "LOC", "ORG", "MISC")) + " \\\\")
    if label == "gpt-oss-120b (high)":
        rows.append("\\midrule")
rows = bold_best(rows, {1: max, 2: min, 3: min, 4: min, 5: min, 6: max, 7: max, 8: max, 9: max, 10: max, 11: max})
tex = r"""\begin{table}[t]
\caption{Errors over the 584 gold entities (LLMs few-shot; means over runs or seeds):
correct, wrong type, wrong boundary and missed entities, and spurious spans (predicted
spans not matched to a gold entity); recall on the 245
entities seen in training or development data and the 339 unseen; F1 per type. Best value
per column in bold. $^\dagger$Single run from our first round.}
\label{tab:errors}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{0.9}
\begin{tabular}{@{}lrrrrrcccccc@{}}
\toprule
 & \multicolumn{5}{c}{Gold entities and spurious spans} & \multicolumn{2}{c}{Recall} & \multicolumn{4}{c}{F1 by type} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-12}
Model & Corr. & Type & Bound. & Miss. & Spur. & Seen & Unseen & PER & LOC & ORG & MISC \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open(f"{OUT}/errors.tex", "w").write(tex)
print("wrote", sorted(os.listdir(OUT)))
