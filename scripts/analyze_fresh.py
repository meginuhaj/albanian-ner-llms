"""Fresh test set against AlbNER test (Step 3): is contamination inflating scores?

For each LLM (few-shot and zero-shot, main pinned settings) and XLM-R base (three seeds):
micro F1 on the 100 fresh sentences (post-October-2026 Wikipedia, labelled by Megi)
against the same configuration on the AlbNER test set (mean of three runs). XLM-R cannot
have seen either set, so its drop measures the change of topic and entity mix. The test
of contamination is the LLM's drop minus XLM-R's drop:
    (F_llm - F_xlmr) on fresh  -  (F_llm - F_xlmr) on AlbNER test
A clearly negative value would mean the LLM loses more on new text than XLM-R does.
Each set is resampled separately (paired within a set, 2000 resamples, seed 42).

Output: logs/round2/fresh_analysis.txt and predictions/round2/fresh_analysis.json
Usage, from inside scripts/:  python analyze_fresh.py
"""
import glob, json
import numpy as np

P2 = "../predictions/round2"


def spans(tags):
    out, start, et = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O":
            if start is not None: out.append((start, i, et))
            start, et = None, None
        elif t.startswith("B-"):
            if start is not None: out.append((start, i, et))
            start, et = i, t[2:]
        else:
            if start is not None and et == t[2:]: continue
            if start is not None: out.append((start, i, et))
            start, et = i, t[2:]
    return out


def counts(path):
    d = json.load(open(path))
    c = np.array([[len(set(spans(g)) & set(spans(p))), len(spans(p)), len(spans(g))]
                  for g, p in zip(d["gold"], d["pred"])]).T
    return c, d


def f1(c, idx):
    tp, np_, ng = c[0][idx].sum(-1), c[1][idx].sum(-1), c[2][idx].sum(-1)
    return np.where(tp == 0, 0.0, 2 * tp / np.maximum(np_ + ng, 1))


rng = np.random.default_rng(42)
IDX = {300: rng.integers(0, 300, (2000, 300)), 100: rng.integers(0, 100, (2000, 100))}


def group(files, n):
    cs = [counts(f)[0] for f in files]
    assert all(c.shape[1] == n for c in cs), files
    return np.mean([f1(c, np.arange(n)) for c in cs]), np.mean([f1(c, IDX[n]) for c in cs], axis=0)


XF = sorted(glob.glob(f"{P2}/fresh/xlmr-base_seed[123]_fresh.json"))
XT = sorted(glob.glob(f"{P2}/xlmr/xlmr-base_seed[123].json"))
assert len(XF) == len(XT) == 3
xf, xf_d = group(XF, 100)
xt, xt_d = group(XT, 300)
MODELS = [("Mistral Large 4", "mistrallarge4", "low_mistral-zdr"), ("Gemma 4 31B", "gemma4-31b", "off_deepinfra-fp8"),
          ("Qwen3.8 27B", "qwen38-27b", "off_deepinfra-fp8"), ("DeepSeek V4 Pro", "deepseekv4pro", "off_deepinfra-fp8"),
          ("gpt-oss-120b", "gptoss120b", "low_deepinfra-bf16"), ("gpt-oss-20b", "gptoss20b", "low_deepinfra-bf16")]
L = [__doc__.split("\n")[0], "", f"XLM-R base (3 seeds): AlbNER {xt:.3f}  fresh {xf:.3f}  drop {xf - xt:+.3f}", "",
     f"{'Model':22s} {'mode':9s} {'AlbNER':>7s} {'fresh':>6s} {'drop':>7s}   drop minus XLM-R drop [95% CI]   fresh vs XLM-R [95% CI]"]
res = []
for label, name, suf in MODELS:
    for mode in ("fewshot", "zeroshot"):
        ff = glob.glob(f"{P2}/{name}_{mode}_fresh_{suf}_r1.json")
        tf = sorted(glob.glob(f"{P2}/{name}_{mode}_test_{suf}_r[123].json"))
        assert len(tf) == 3
        if len(ff) != 1:
            L.append(f"{label:22s} {mode:9s} missing fresh run"); continue
        cfg = json.load(open(ff[0]))["config"]
        assert cfg["complete"], ff[0]
        lf, lf_d = group(ff, 100)
        lt, lt_d = group(tf, 300)
        dd = (lf - xf) - (lt - xt)
        dd_d = (lf_d - xf_d) - (lt_d - xt_d)
        lo, hi = np.percentile(dd_d, [2.5, 97.5])
        flo, fhi = np.percentile(lf_d - xf_d, [2.5, 97.5])
        res.append({"model": label, "mode": mode, "albner": round(float(lt), 4), "fresh": round(float(lf), 4),
                    "drop": round(float(lf - lt), 4), "drop_minus_xlmr": round(float(dd), 4),
                    "ci": [round(float(lo), 4), round(float(hi), 4)],
                    "fresh_minus_xlmr": round(float(lf - xf), 4), "fresh_ci": [round(float(flo), 4), round(float(fhi), 4)],
                    "json_failures": cfg.get("json_failures"), "cost_usd": cfg.get("cost_usd")})
        st = lambda a, b: "*" if a > 0 or b < 0 else " "
        L.append(f"{label:22s} {mode:9s} {lt:7.3f} {lf:6.3f} {lf - lt:+7.3f}   {dd:+.3f} [{lo:+.3f}, {hi:+.3f}]{st(lo, hi)}"
                 f"          {lf - xf:+.3f} [{flo:+.3f}, {fhi:+.3f}]{st(flo, fhi)}")
open("../logs/round2/fresh_analysis.txt", "w").write("\n".join(L) + "\n")
json.dump({"xlmr_base": {"albner": round(float(xt), 4), "fresh": round(float(xf), 4)}, "models": res},
          open(f"{P2}/fresh_analysis.json", "w"), indent=1)
print("\n".join(L))
