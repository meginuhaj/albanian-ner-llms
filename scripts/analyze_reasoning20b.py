"""Reasoning effort for a second model (6 Dec): gpt-oss-20b few-shot at high against low,
pinned deepinfra/bf16, three runs each (reasoning20b_runs.sh), next to gpt-oss-120b.
Bootstrap code and conventions are those of bootstrap_round2.py (its definitions are run
from its own source): 2000 resamples, seed 42, each side the mean of its runs.

Output: logs/round2/reasoning20b.txt and predictions/round2/reasoning20b.json
Usage, from inside scripts/:  python analyze_reasoning20b.py
"""
import glob, json, os, statistics as st

DOC = __doc__
_src = open("bootstrap_round2.py", encoding="utf-8").read()
exec(_src[:_src.index("for key, label, pat in [")])  # Run, load_runs, grp, compare, seeds, P2, ...

def cfgs(pat):
    fs = sorted(glob.glob(f"{P2}/{pat}_r[123].json")); assert len(fs) == 3, pat
    cs = [json.load(open(f))["config"] for f in fs]
    # Runs made before the "complete" field existed count as complete when no request failed.
    ok = [c.get("complete", c.get("api_errors", 0) == 0) and c["sentences"] == 300 for c in cs]
    if not all(ok):
        assert os.environ.get("ALLOW_INCOMPLETE"), f"incomplete run in {pat}; set ALLOW_INCOMPLETE=1 for a preview"
        print(f"PREVIEW: {pat} has {ok.count(False)} incomplete run(s)")
    return cs

L = [DOC.split("\n")[0], "2000 resamples, seed 42. * = 95% CI excludes 0.", ""]
for label, pat in [("gpt-oss 20B low", "gptoss20b_fewshot_test_low_deepinfra-bf16"),
                   ("gpt-oss 20B high", "gptoss20b_fewshot_test_high_deepinfra-bf16"),
                   ("gpt-oss 120B low", "gptoss120b_fewshot_test_low_deepinfra-bf16"),
                   ("gpt-oss 120B high", "gptoss120b_fewshot_test_high_deepinfra-bf16")]:
    cs = cfgs(pat)
    L.append(f"{label:18s} F1 {st.mean(c['micro_f1'] for c in cs):.3f} ({min(c['micro_f1'] for c in cs):.3f}-"
             f"{max(c['micro_f1'] for c in cs):.3f})  cost/1000 ${st.mean(c['cost_per_1000_sentences_usd'] for c in cs):.3f}"
             f"  median latency {st.mean(c['median_latency_s'] for c in cs):.1f}s  truncated {sum(c.get('truncated', 0) for c in cs)}"
             f"  invalid JSON {sum(c.get('json_failures', 0) for c in cs)}  reasoning tokens/run {st.mean(c['reasoning_tokens'] for c in cs):,.0f}")
L.append("")
h20 = grp("gpt-oss 20B high", "gptoss20b_fewshot_test_high_deepinfra-bf16")
l20 = grp("gpt-oss 20B low", "gptoss20b_fewshot_test_low_deepinfra-bf16")
h120 = grp("gpt-oss 120B high", "gptoss120b_fewshot_test_high_deepinfra-bf16")
out = []
for a, b in [(h20, l20), (h20, seeds("XLM-R large", "large")), (h20, seeds("XLM-R base", "base")),
             (h20, grp("gpt-oss 120B low", "gptoss120b_fewshot_test_low_deepinfra-bf16")), (h20, h120),
             (h20, grp("Gemma 4 31B", "gemma4-31b_fewshot_test_off_deepinfra-fp8")),
             (h20, grp("Qwen 3.8 27B", "qwen38-27b_fewshot_test_off_deepinfra-fp8"))]:
    r = compare(a, b); out.append(r)
    L.append(f"  {a[0]:18s} vs {b[0]:18s} {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
             f"{'*' if r['significant'] else ' '}  pairs {r['pairs_significant']}")
open("../logs/round2/reasoning20b.txt", "w").write("\n".join(L) + "\n")
json.dump(out, open(f"{P2}/reasoning20b.json", "w"), indent=1, default=str)
print("\n".join(L))
