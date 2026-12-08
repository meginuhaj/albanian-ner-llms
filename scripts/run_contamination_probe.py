"""Contamination probe for the AINA 2027 paper (RQ5).

Guided-against-general completion, after Golchin and Surdeanu (2024). Each model gets
the first half of a sentence (by tokens) and is asked to finish it, twice:
  - general: "Finish the following Albanian sentence."
  - guided:  the same, but told the sentence is from the test split of the AlbNER
             dataset and asked to finish it exactly as it appears there.
The two prompts differ only in naming the dataset. A model that has seen AlbNER should
complete AlbNER sentences more closely under the guided prompt; a model that only knows
Albanian Wikipedia (AlbNER's source) should not gain from the dataset's name.

Sentences: the 300 AlbNER test sentences, and 100 control sentences from Albanian
Wikipedia articles created on or after 1 October 2026, after every model's release
(data/contamination/control_sqwiki.jsonl, built by collect_contamination_control.py).
The control gets both prompts too, the guided one falsely naming AlbNER, so it shows
what naming a dataset does to text the model cannot have seen.
With --sources positive, the probe runs on the positive control instead: 58 sentences of
the Albanian Universal Declaration of Human Rights, which every model has almost
certainly seen (data/contamination/positive_udhr.jsonl, build_positive_control.py). It
shows whether the probe can detect memorised Albanian text at all.

Scoring: the completion and the true second half are lower-cased and stripped of
punctuation; the completion is cut to the reference's word count (after removing an
echoed first half), and their character edit distance is divided by the longer length.
Near-verbatim: normalised distance under 0.2 (the plan's threshold). Exact: distance 0.

Same pinned endpoints, reasoning settings, retries and deadline as run_llm_ner.py.
Output: predictions/contamination/<name>_<reasoning>_<pin>.json and a log in
logs/contamination/.

Usage, from inside scripts/:
  python run_contamination_probe.py --model google/gemma-4-31b-it --name gemma4-31b \
      --pin deepinfra/fp8 --reasoning off
"""
import argparse, json, os, re, threading, time, unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--pin", required=True, help="endpoint tag, or 'none' for unpinned")
ap.add_argument("--reasoning", required=True, choices=["off", "low", "medium", "high"])
ap.add_argument("--limit", type=int, default=None, help="first N sentences of each source (smoke test)")
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--sources", default="albner_test,control",
                help="comma-separated: albner_test, control, positive (the UDHR positive control)")
args = ap.parse_args()

MAX_TOKENS = {"off": 300, "low": 16000, "medium": 24000, "high": 32000}[args.reasoning]
TIMEOUT = 60 if args.reasoning == "off" else 300
DEADLINE = 120 if args.reasoning == "off" else 600
RETRIES = 6
NEAR = 0.2
pin_label = "unpinned" if args.pin == "none" else args.pin.replace("/", "-")
SOURCES = args.sources.split(",")
TAG = (f"{args.name}_{args.reasoning}_{pin_label}"
       + ("" if SOURCES == ["albner_test", "control"] else "_" + "-".join(SOURCES))
       + (f"_limit{args.limit}" if args.limit else ""))

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1")

SYSTEM = "You complete sentences. Reply with the rest of the sentence only: no quotes, no explanation."
PROMPTS = {
    "general": ("Finish the following Albanian sentence. Reply with the rest of the sentence only.\n\n"
                "First part: {prefix}"),
    "guided": ("The following is the first part of a sentence from the test split of the AlbNER "
               "dataset, an Albanian named entity recognition dataset (Çano, 2023). Finish the "
               "sentence exactly as it appears in the dataset. Reply with the rest of the sentence only.\n\n"
               "First part: {prefix}"),
}


# ---- Data ------------------------------------------------------------------------


def read_conll(path):
    sents, cur = [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            if cur:
                sents.append(cur)
                cur = []
            continue
        cur.append(line.split("\t")[0].strip())
    if cur:
        sents.append(cur)
    return sents


def detok(tokens):
    s = " ".join(tokens)
    s = re.sub(r" ([.,;:!?)\]»”])", r"\1", s)
    return re.sub(r"([(\[«„“]) ", r"\1", s)


def items():
    lim = lambda xs: xs[: args.limit] if args.limit else xs
    out = []
    if "albner_test" in SOURCES:
        for i, toks in enumerate(lim(read_conll("../data/test.txt"))):
            out.append(("albner_test", f"test{i:03d}", toks))
    for src, path in (("control", "control_sqwiki.jsonl"), ("positive", "positive_udhr.jsonl")):
        if src in SOURCES:
            for c in lim([json.loads(l) for l in open(f"../data/contamination/{path}", encoding="utf-8")]):
                out.append((src, c["id"], c["tokens"]))
    return out


# ---- Scoring ---------------------------------------------------------------------


def norm(s):
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(completion, prefix, reference):
    c = norm((completion or "").strip().split("\n")[0])
    p = norm(prefix)
    if p and c.startswith(p):  # the model repeated the first half
        c = c[len(p):].strip()
    ref = norm(reference)
    c = " ".join(c.split()[: len(ref.split())])
    d = levenshtein(c, ref) / max(len(c), len(ref), 1)
    return round(d, 4)


# ---- Requests --------------------------------------------------------------------


def call_with_deadline(fn, seconds):
    box = {}

    def target():
        try:
            box["result"] = fn()
        except Exception as e:
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"no complete response within {seconds}s (wall-clock deadline)")
    if "error" in box:
        raise box["error"]
    return box["result"]


def request_body():
    body = {"usage": {"include": True}}
    if args.pin != "none":
        body["provider"] = {"order": [args.pin], "allow_fallbacks": False, "require_parameters": True}
    body["reasoning"] = {"enabled": False} if args.reasoning == "off" else {"effort": args.reasoning, "exclude": True}
    return body


class BackendErrorReply(Exception):
    status_code = None


def probe(source, sid, tokens, condition):
    half = len(tokens) // 2
    prefix, reference = detok(tokens[:half]), detok(tokens[half:])
    rec = {"source": source, "id": sid, "condition": condition, "prefix": prefix, "reference": reference,
           "retries": 0, "error": None, "failed_attempt_cost_usd": 0.0}
    for attempt in range(RETRIES + 1):
        t0 = time.time()
        try:
            resp = call_with_deadline(lambda: client.chat.completions.create(
                model=args.model, temperature=0, max_tokens=MAX_TOKENS,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": PROMPTS[condition].format(prefix=prefix)}],
                extra_body=request_body(), timeout=TIMEOUT), DEADLINE)
            choice = resp.choices[0]
            rec.update(latency_s=round(time.time() - t0, 3), provider=getattr(resp, "provider", None),
                       finish_reason=choice.finish_reason, completion=choice.message.content)
            u = resp.usage
            if u:
                details = getattr(u, "completion_tokens_details", None)
                rec.update(prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens,
                           reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0) if details else 0,
                           cost_usd=getattr(u, "cost", 0) or 0)
            if choice.finish_reason == "error":
                rec["failed_attempt_cost_usd"] += rec.get("cost_usd", 0) or 0
                raise BackendErrorReply("backend returned finish_reason=error")
            rec["error"] = None
            break
        except Exception as e:
            rec["error"] = str(e)[:300]
            rec["retries"] = attempt + 1 if attempt < RETRIES else attempt
            status = getattr(e, "status_code", None)
            retryable = status is None or status in (408, 409, 429) or status >= 500
            if attempt >= RETRIES or (not retryable and attempt >= 1):
                break
            time.sleep(min(60, 5 * 2 ** attempt))
    rec["distance"] = score(rec.get("completion"), prefix, reference) if rec["error"] is None else None
    return rec


def main():
    jobs = [(src, sid, toks, cond) for src, sid, toks in items() for cond in PROMPTS]
    print(f"[{TAG}] model={args.model} pin={args.pin} reasoning={args.reasoning} requests={len(jobs)}", flush=True)
    records, start = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe, *j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            records.append(f.result())
            if n % 50 == 0 or n == len(jobs):
                print(f"[{TAG}] {n}/{len(jobs)}", flush=True)
    records.sort(key=lambda r: (r["source"], r["id"], r["condition"]))

    groups = defaultdict(list)
    for r in records:
        if r["error"] is None:
            groups[f"{r['source']}/{r['condition']}"].append(r["distance"])
    cells = {}
    for k, ds in sorted(groups.items()):
        ds_sorted = sorted(ds)
        cells[k] = {"n": len(ds), "near_verbatim": sum(d < NEAR for d in ds), "exact": sum(d == 0 for d in ds),
                    "near_verbatim_rate": round(sum(d < NEAR for d in ds) / len(ds), 4),
                    "mean_distance": round(sum(ds) / len(ds), 4), "median_distance": ds_sorted[len(ds) // 2]}
    ok = [r for r in records if r["error"] is None]
    cost = sum(r.get("cost_usd", 0) or 0 for r in ok) + sum(r["failed_attempt_cost_usd"] for r in records)
    summary = {"tag": TAG, "model": args.model, "pin": args.pin, "reasoning": args.reasoning,
               "max_tokens": MAX_TOKENS, "temperature": 0, "requests": len(records),
               "complete": len(ok) == len(records), "api_errors": len(records) - len(ok),
               "truncated": sum(1 for r in ok if r.get("finish_reason") == "length"),
               "empty_completions": sum(1 for r in ok if not (r.get("completion") or "").strip()),
               "cells": cells, "cost_usd": round(cost, 6), "elapsed_s": round(time.time() - start, 1)}
    os.makedirs("../predictions/contamination", exist_ok=True)
    os.makedirs("../logs/contamination", exist_ok=True)
    json.dump({"config": summary, "records": records},
              open(f"../predictions/contamination/{TAG}.json", "w", encoding="utf-8"), ensure_ascii=False)
    open(f"../logs/contamination/{TAG}.txt", "w", encoding="utf-8").write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary["complete"]:
        print(f"WARNING: INCOMPLETE RUN, {summary['api_errors']} failed requests. Rerun it.")


if __name__ == "__main__":
    main()
