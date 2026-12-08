"""Paired bootstrap for recall on seen and unseen test entities (main.tex, Section 4.5).

Same conventions as bootstrap_round2.py: 2000 resamples of the 300 test sentences, seed 42,
the same resampled sentence sets for every run; each side is the mean over its 3 runs (or
3 seeds). Recall = correct gold entities / gold entities, within the seen or unseen group.
"Seen" and "correct" are defined exactly as in analyze_round2_errors.py (case-sensitive
match against entities annotated in train+dev: 245 seen, 339 unseen).

Output: logs/round2/bootstrap_seen_unseen.txt
Usage, from inside scripts/:  python bootstrap_seen_unseen.py
"""
import glob, json
import numpy as np

P2 = "../predictions/round2"


def read_conll(path):
    out, toks, tags = [], [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            if toks:
                out.append((toks, tags)); toks, tags = [], []
        else:
            p = line.split(); toks.append(p[0]); tags.append(p[-1])
    if toks:
        out.append((toks, tags))
    return out


def spans(tags):  # seqeval-style, as in analyze_round2_errors.py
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
KNOWN = {" ".join(t[s:e]) for t, g in POOL for s, e, _ in spans(g)}
SEEN = [[" ".join(t[s:e]) in KNOWN for s, e, _ in spans(g)] for t, g in TEST]
assert sum(map(len, SEEN)) == 584 and sum(map(sum, SEEN)) == 245


def counts(path):
    d = json.load(open(path))
    assert d["gold"] == [g for _, g in TEST]
    c = np.zeros((4, 300))  # seen correct, seen gold, unseen correct, unseen gold
    for i, (g, p) in enumerate(zip(d["gold"], d["pred"])):
        ps = set(spans(p))
        for sp, seen in zip(spans(g), SEEN[i]):
            k = 0 if seen else 2
            c[k + 1, i] += 1
            c[k, i] += sp in ps
    return c


def main():
    RNG = np.random.default_rng(42)
    IDX = RNG.integers(0, 300, size=(2000, 300))


    def recall_dist(files, group):
        """Bootstrap distribution and point value of recall, each the mean over the runs."""
        k = 0 if group == "seen" else 2
        cs = [counts(f) for f in files]
        dist = np.mean([c[k][IDX].sum(1) / c[k + 1][IDX].sum(1) for c in cs], axis=0)
        point = np.mean([c[k].sum() / c[k + 1].sum() for c in cs])
        return dist, point


    def g3(pat):
        fs = sorted(glob.glob(f"{P2}/{pat}_r[123].json")); assert len(fs) == 3, pat; return fs


    LLMS = [("Mistral Large 4", g3("mistrallarge4_fewshot_test_low_mistral-zdr")),
            ("Gemma 4 31B", g3("gemma4-31b_fewshot_test_off_deepinfra-fp8")),
            ("Qwen3.8 27B", g3("qwen38-27b_fewshot_test_off_deepinfra-fp8")),
            ("DeepSeek V4 Pro", g3("deepseekv4pro_fewshot_test_off_deepinfra-fp8"))]
    FT = [("XLM-R large", sorted(glob.glob(f"{P2}/xlmr/xlmr-large_seed[123].json"))),
          ("XLM-R base", sorted(glob.glob(f"{P2}/xlmr/xlmr-base_seed[123].json")))]
    assert all(len(f) == 3 for _, f in FT)

    L = [__doc__.split("\n")[0], "2000 resamples, seed 42. * = 95% CI excludes 0.", ""]
    for group in ("seen", "unseen"):
        L.append(f"== Recall on {group} entities")
        for la, fa in LLMS:
            da, pa = recall_dist(fa, group)
            for lb, fb in FT:
                db, pb = recall_dist(fb, group)
                d = da - db
                lo, hi = np.percentile(d, [2.5, 97.5])
                sig = "*" if lo > 0 or hi < 0 else " "
                L.append(f"  {la:16s} {pa:.3f}  vs  {lb:12s} {pb:.3f}   diff {pa - pb:+.3f} [{lo:+.3f}, {hi:+.3f}]{sig}")
        L.append("")
    open("../logs/round2/bootstrap_seen_unseen.txt", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
