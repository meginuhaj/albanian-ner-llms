"""Analyse the contamination probe (run_contamination_probe.py), per model.

For each model and source (AlbNER test, post-October-2026 control):
  - near-verbatim rate (normalised edit distance < 0.2) and mean distance, for the
    general and the guided prompt;
  - guided effect: mean(general distance - guided distance) over the same sentences,
    with a paired bootstrap 95% CI (2,000 resamples, seed 42, as in the other
    bootstrap scripts). Positive means the guided prompt got closer to the reference.
Contamination signal (Golchin and Surdeanu 2024): on AlbNER, the guided prompt is
significantly closer than the general one, and more so than on the control, where
naming AlbNER cannot help. The script also tests that difference (AlbNER guided effect
minus control guided effect, bootstrapped over both sets independently), and AlbNER
against the control under the general prompt.

Requests that failed are left out of both conditions for that sentence (pairs only).
A robustness line repeats the guided effect without sentences where either answer
was empty.
Upper limits: for each model, the top of the 95% CI of the guided effect on AlbNER and
of its excess over the control, and a Wilson upper bound on the guided near-verbatim
rate; these say how large any contamination effect could be, not only that none was
significant.
Positive control (files *_positive.json): near-verbatim rate and mean distance on the
Albanian UDHR, compared with the control under the general prompt; if the probe finds
the UDHR far easier than the control, it can detect memorised Albanian text.
Output: printed table and logs/contamination/analysis.txt (same text).

Usage, from inside scripts/:  python analyze_contamination.py
"""
import glob, json, os
import numpy as np

N, SEED, NEAR = 2000, 42, 0.2
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def pairs(records, source, drop_empty=False):
    """Paired distances; with drop_empty, sentences where either answer is empty are
    left out (an empty answer scores 1.0, so a model that declines more under one
    prompt would otherwise look worse under it)."""
    d, empty = {}, set()
    for r in records:
        if r["source"] == source and r["error"] is None:
            d.setdefault(r["id"], {})[r["condition"]] = r["distance"]
            if not (r.get("completion") or "").strip():
                empty.add(r["id"])
    ids = sorted(i for i, v in d.items() if len(v) == 2 and not (drop_empty and i in empty))
    return np.array([d[i]["general"] for i in ids]), np.array([d[i]["guided"] for i in ids])


def boot_mean(x, rng):
    idx = rng.integers(0, len(x), size=(N, len(x)))
    return x[idx].mean(axis=1)


def ci(dist):
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return lo, hi, (lo > 0 or hi < 0)


files = sorted(f for f in glob.glob("../predictions/contamination/*.json") if "_positive" not in f)
uppers = []
out("Contamination probe: guided against general completion (Golchin and Surdeanu 2024).")
out("Near-verbatim = normalised edit distance < 0.2. Guided effect = mean(general - guided)")
out("distance; positive means naming AlbNER brought the completion closer. 95% paired")
out(f"bootstrap CIs, {N} resamples, seed {SEED}. * = CI excludes 0.\n")
for f in files:
    d = json.load(open(f))
    cfg, recs = d["config"], d["records"]
    rng = np.random.default_rng(SEED)
    out(f"== {cfg['tag']}  (requests {cfg['requests']}, failed {cfg['api_errors']}, "
        f"truncated {cfg['truncated']}, empty {cfg['empty_completions']}, ${cfg['cost_usd']:.3f})")
    eff = {}
    for src in ("albner_test", "control"):
        g, q = pairs(recs, src)
        diff = g - q
        bd = boot_mean(diff, rng)
        lo, hi, sig = ci(bd)
        eff[src] = (diff, bd)
        out(f"  {src:12s} n={len(g):3d}  near-verbatim general {np.mean(g < NEAR):.3f} ({int(np.sum(g < NEAR))}) "
            f"guided {np.mean(q < NEAR):.3f} ({int(np.sum(q < NEAR))})  exact {int(np.sum(g == 0))}/{int(np.sum(q == 0))}  "
            f"mean dist {g.mean():.3f}/{q.mean():.3f}  guided effect {diff.mean():+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if sig else ''}")
    rob = {}
    for src in ("albner_test", "control"):
        g, q = pairs(recs, src, drop_empty=True)
        diff = g - q
        bd = boot_mean(diff, rng)
        lo, hi, sig = ci(bd)
        rob[src] = bd
        out(f"    without empty answers, {src:12s} n={len(g):3d}  guided effect {diff.mean():+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if sig else ''}")
    dd = eff["albner_test"][1] - eff["control"][1]
    lo, hi, sig = ci(dd)
    out(f"  guided effect, AlbNER minus control: {eff['albner_test'][0].mean() - eff['control'][0].mean():+.3f} "
        f"[{lo:+.3f},{hi:+.3f}]{'*' if sig else ''}")
    # Upper limits: the most the data allow, at 95% confidence.
    g, q = pairs(recs, "albner_test")
    _, hi_eff, _ = ci(eff["albner_test"][1])
    _, hi_dd, _ = ci(dd)
    k, n = int(np.sum(q < NEAR)), len(q)
    z = 1.96
    wilson_hi = (k / n + z * z / (2 * n) + z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    uppers.append((cfg["tag"], hi_eff, hi_dd, wilson_hi, k, n))
    out(f"  upper limits (95%): guided effect on AlbNER at most {hi_eff:+.3f}; excess over control at most "
        f"{hi_dd:+.3f}; guided near-verbatim rate on AlbNER at most {wilson_hi:.3f} ({k}/{n}, Wilson)")
    ga, _ = pairs(recs, "albner_test")
    gc, _ = pairs(recs, "control")
    bd = boot_mean(gc, rng) - boot_mean(ga, rng)
    lo, hi, sig = ci(bd)
    out(f"  general prompt, control minus AlbNER mean distance: {gc.mean() - ga.mean():+.3f} "
        f"[{lo:+.3f},{hi:+.3f}]{'*' if sig else ''}  (positive = AlbNER completed more closely)\n")

if uppers:
    out("== Upper limits across models (95%)")
    for tag, e, dd_, w, k, n in uppers:
        out(f"  {tag:34s} guided effect <= {e:+.3f}   excess over control <= {dd_:+.3f}   guided near-verbatim <= {w:.3f}")
    out(f"  largest: guided effect <= {max(u[1] for u in uppers):+.3f}, excess over control <= "
        f"{max(u[2] for u in uppers):+.3f}, guided near-verbatim rate <= {max(u[3] for u in uppers):.3f}\n")

# Positive control: can the probe detect memorised Albanian text at all?
pos = sorted(glob.glob("../predictions/contamination/*_positive.json"))
if pos:
    out("== Positive control: Albanian UDHR (text the models have almost certainly seen), general prompt")
    for f in pos:
        d = json.load(open(f))
        g, _ = pairs(d["records"], "positive")
        main = f.replace("_positive.json", ".json")
        line = (f"  {d['config']['tag']:44s} n={len(g)}  near-verbatim {np.mean(g < NEAR):.3f} ({int(np.sum(g < NEAR))})  "
                f"exact {int(np.sum(g == 0))}  mean dist {g.mean():.3f}")
        if os.path.exists(main):
            recs = json.load(open(main))["records"]
            ga, _ = pairs(recs, "albner_test")
            gc, _ = pairs(recs, "control")
            rng = np.random.default_rng(SEED)
            lo, hi, sig = ci(boot_mean(gc, rng) - boot_mean(g, rng))
            line += (f"  | AlbNER {ga.mean():.3f}, control {gc.mean():.3f}; control minus UDHR "
                     f"{gc.mean() - g.mean():+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if sig else ''}")
        out(line)
    out("")

os.makedirs("../logs/contamination", exist_ok=True)
open("../logs/contamination/analysis.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
