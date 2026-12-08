"""Pool-size test (Alex's email 5 Dec): how much labelled data does retrieval need?

Few-shot runs with the five examples retrieved from a random subset of 25, 50 or 100
training sentences (three subsets each, pool seeds 1-3, one run each; pool_size_runs.sh),
against the main few-shot runs with all 500 (three runs) and zero-shot (three runs).
Bootstrap code and conventions are those of bootstrap_round2.py (its definitions are run
from its own source): 2000 resamples, seed 42, each side the mean of its runs. For a
pool size, the three runs are three different subsets, so the interval includes the
effect of which sentences happen to be labelled.

Output: logs/round2/pool_size.txt and predictions/round2/pool_size.json
Usage, from inside scripts/:  python analyze_pool_size.py
"""
import glob, json

DOC = __doc__
_src = open("bootstrap_round2.py", encoding="utf-8").read()
exec(_src[:_src.index("for key, label, pat in [")])  # Run, load_runs, grp, compare, P2, ...
XL, XB = seeds("XLM-R large", "large"), seeds("XLM-R base", "base")

MODELS = [("Gemma 4 31B", "gemma4-31b", "off_deepinfra-fp8"), ("Qwen3.8 27B", "qwen38-27b", "off_deepinfra-fp8")]
L = [DOC.split("\n")[0], "2000 resamples, seed 42. * = 95% CI excludes 0.", ""]
out = []
for label, name, suf in MODELS:
    full = grp(f"{label} pool 500", f"{name}_fewshot_test_{suf}")
    zs = grp(f"{label} zero-shot", f"{name}_zeroshot_test_{suf}")
    L.append(f"== {label}")
    L.append(f"  zero-shot     {np.mean([r.f1 for r in zs[1]]):.3f}")
    for n in (25, 50, 100):
        files = sorted(glob.glob(f"{P2}/{name}_fewshot_test_{suf}_r1_pool{n}s[123].json"))
        assert len(files) == 3, (name, n, files)
        for f in files:
            c = json.load(open(f))["config"]
            assert c["complete"] and c["pool"] == n and c["sentences"] == 300, f
        g = (f"{label} pool {n}", load_runs(f"{label} pool {n}", files))
        f1s = [r.f1 for r in g[1]]
        vs_full, vs_zs = compare(g, full), compare(g, zs)
        vs_xl, vs_xb = compare(g, XL), compare(g, XB)
        out += [vs_full, vs_zs, vs_xl, vs_xb]
        mark = lambda r: "*" if r["significant"] else " "
        L.append(f"  pool {n:3d}      {np.mean(f1s):.3f} ({min(f1s):.3f}-{max(f1s):.3f})   "
                 f"vs 500: {vs_full['diff']:+.3f} [{vs_full['ci'][0]:+.3f}, {vs_full['ci'][1]:+.3f}]{mark(vs_full)}   "
                 f"vs zero-shot: {vs_zs['diff']:+.3f} [{vs_zs['ci'][0]:+.3f}, {vs_zs['ci'][1]:+.3f}]{mark(vs_zs)}")
        L.append(f"                 vs XLM-R large (500): {vs_xl['diff']:+.3f} [{vs_xl['ci'][0]:+.3f}, {vs_xl['ci'][1]:+.3f}]{mark(vs_xl)}"
                 f"   vs XLM-R base (500): {vs_xb['diff']:+.3f} [{vs_xb['ci'][0]:+.3f}, {vs_xb['ci'][1]:+.3f}]{mark(vs_xb)}")
    # Added 5 Dec (Alex/Claude): 5 fixed random examples, no retrieval (run_llm_ner.py --fixed,
    # three draws, seeds 1-3). Only run for Gemma.
    ffiles = sorted(glob.glob(f"{P2}/{name}_fewshot_test_{suf}_r1_fixed5-pool500-s[123].json"))
    if ffiles:
        assert len(ffiles) == 3, ffiles
        for f in ffiles:
            c = json.load(open(f))["config"]
            assert c["complete"] and c["sentences"] == 300, f
        g = (f"{label} 5 fixed examples", load_runs(f"{label} 5 fixed examples", ffiles))
        f1s = [r.f1 for r in g[1]]
        vs_full, vs_zs = compare(g, full), compare(g, zs)
        vs_xl, vs_xb = compare(g, XL), compare(g, XB)
        out += [vs_full, vs_zs, vs_xl, vs_xb]
        mark = lambda r: "*" if r["significant"] else " "
        L.append(f"  5 fixed       {np.mean(f1s):.3f} ({min(f1s):.3f}-{max(f1s):.3f})   "
                 f"vs 500: {vs_full['diff']:+.3f} [{vs_full['ci'][0]:+.3f}, {vs_full['ci'][1]:+.3f}]{mark(vs_full)}   "
                 f"vs zero-shot: {vs_zs['diff']:+.3f} [{vs_zs['ci'][0]:+.3f}, {vs_zs['ci'][1]:+.3f}]{mark(vs_zs)}")
        L.append(f"                 vs XLM-R large (500): {vs_xl['diff']:+.3f} [{vs_xl['ci'][0]:+.3f}, {vs_xl['ci'][1]:+.3f}]{mark(vs_xl)}"
                 f"   vs XLM-R base (500): {vs_xb['diff']:+.3f} [{vs_xb['ci'][0]:+.3f}, {vs_xb['ci'][1]:+.3f}]{mark(vs_xb)}")
    L.append(f"  pool 500      {np.mean([r.f1 for r in full[1]]):.3f} (main runs)")
    L.append("")
open("../logs/round2/pool_size.txt", "w").write("\n".join(L) + "\n")
json.dump(out, open(f"{P2}/pool_size.json", "w"), indent=1)
print("\n".join(L))
