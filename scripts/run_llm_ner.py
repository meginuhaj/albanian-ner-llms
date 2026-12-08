"""Round-2 LLM NER runner for the AINA 2027 paper.

One script for every new-model run: zero-shot or retrieved few-shot, dev or
test, pinned or unpinned, with a reasoning setting. The prompts, the LaBSE
retrieval (k=5), the JSON parsing and the span-to-BIO mapping are copied
unchanged from run_ner_model_tier.py and run_fewshot_model_tier.py, so the new
scores are directly comparable to the old model tiers.

What is new, all of it bookkeeping rather than method:
  - provider pinning by endpoint tag (e.g. "deepinfra/bf16"), no fallbacks,
    and require_parameters so a provider cannot silently drop temperature or
    the reasoning setting;
  - a reasoning setting (off, low, medium, high), with its own max_tokens
    budget, because reasoning tokens count toward max_tokens;
  - an output cap for every run (the old tier runs had none);
  - per-request records: provider, finish_reason, prompt/completion/reasoning
    tokens, cost, latency, raw answer, error, retries;
  - retries with backoff on API errors (each retry is recorded); a run with requests
    that still failed is marked "complete": false and should be rerun;
  - a wall-clock deadline per request, so a dropped connection cannot hang a run.

Usage (run from inside scripts/, like every other script):
  python run_llm_ner.py --model openai/gpt-oss-120b --name gptoss120b \
      --mode fewshot --split test --pin deepinfra/bf16 --reasoning low --run 1
  --pin none     runs unpinned (OpenRouter chooses the backend)
  --limit N      only the first N sentences (smoke tests)

Outputs:
  ../logs/round2/<tag>.txt          summary, per-type report, usage
  ../predictions/round2/<tag>.json  gold, pred, per-request records, config
"""
import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI
from seqeval.metrics import classification_report, f1_score

# ---- Arguments ---------------------------------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="OpenRouter model ID (use the dated ID)")
ap.add_argument("--name", required=True, help="short name used in file names")
ap.add_argument("--mode", choices=["zeroshot", "fewshot"], required=True)
ap.add_argument("--split", choices=["dev", "test", "fresh"], required=True,
                help="fresh = the 100 post-October-2026 Wikipedia sentences labelled for the contamination check (added 6 Dec)")
ap.add_argument("--pin", required=True, help="endpoint tag such as deepinfra/bf16, or 'none' for unpinned")
ap.add_argument("--reasoning", choices=["none", "off", "low", "medium", "high"], default="off",
                help="'off' disables reasoning; gpt-oss cannot disable it, so use low there; "
                     "'none' sends no reasoning parameter, for older models without reasoning")
ap.add_argument("--run", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--workers", type=int, default=5)
ap.add_argument("--pool", type=int, default=0,
                help="few-shot only: retrieve from a random subset of this many training sentences "
                     "(0 = all 500, the main setting). Added 5 Dec for the pool-size test.")
ap.add_argument("--pool-seed", type=int, default=1, help="seed that draws the --pool subset")
ap.add_argument("--fixed", action="store_true",
                help="few-shot only: no retrieval; the same K random examples (drawn from the pool, "
                     "or from all 500, with --pool-seed + 1000) for every sentence. Added 5 Dec.")
ap.add_argument("--backend", choices=["openrouter", "together", "together-serverless"], default="openrouter",
                help="'together' sends requests to a Together AI dedicated endpoint (v2; --model is "
                     "the endpoint name, e.g. <account>/albner-gemma4-31b-ft); 'together-serverless' "
                     "to Together's pay-per-token API; for both, --pin is a label only")
args = ap.parse_args()

# Output budget. Legitimate answers need under 200 tokens (at most 8 gold entities
# per sentence), so 1000 only stops runaway generation. Reasoning budgets are much
# larger because reasoning tokens count toward max_tokens. In the dev pilot, Mistral
# Large 4 at "low" hit a 4000 cap on 8 of 100 sentences (median 1161 reasoning tokens),
# so the budgets were raised; all pinned endpoints allow at least 32768 output tokens.
MAX_TOKENS = {"none": 1000, "off": 1000, "low": 16000, "medium": 24000, "high": 32000}[args.reasoning]
TIMEOUT = 60 if args.reasoning in ("none", "off") else 300
# TIMEOUT is per read. OpenRouter can keep a slow request open with filler bytes, and a
# connection dropped by laptop sleep can wait indefinitely, so each request also gets a
# hard wall-clock deadline, after which it is retried like any other API error.
DEADLINE = 120 if args.reasoning in ("none", "off") else 600
# Retries: a request refused for rate limiting or a server error is retried up to 6 times,
# waiting 5, 10, 20, 40, 60 and 60 seconds (about 3 minutes in total). A client error such
# as 400 is retried once only, since repeating it will not help. A request that still fails
# becomes an empty prediction, and the run is marked incomplete so it gets rerun.
# A reply the backend itself marks finish_reason = "error" is treated the same way: it is
# retried, its cost is still counted, and it is logged in backend_error_replies. (Added
# 4 Dec after Venice int4 returned such replies; runs before then did not retry them.)
RETRIES = 6


class BackendErrorReply(Exception):
    status_code = None
K = 5
EMBED_MODEL = "sentence-transformers/LaBSE"

pin_label = "unpinned" if args.pin == "none" else args.pin.replace("/", "-")
TAG = f"{args.name}_{args.mode}_{args.split}_{args.reasoning}_{pin_label}_r{args.run}"
if args.fixed:
    TAG += f"_fixed{K}-pool{args.pool or 500}-s{args.pool_seed}"
elif args.pool:
    TAG += f"_pool{args.pool}s{args.pool_seed}"
if args.limit:
    TAG += f"_limit{args.limit}"

load_dotenv()
if args.backend.startswith("together"):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "finetune"))
    from together_client import api_key as together_api_key
    # Dedicated endpoints (v2) are served from api-inference; serverless from the main API.
    url = "https://api-inference.together.ai/v1" if args.backend == "together" else "https://api.together.xyz/v1"
    client = OpenAI(api_key=together_api_key(), base_url=url)
else:
    client = OpenAI(api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1")

# ---- Data and mapping (unchanged from the round-1 scripts) -------------------------


def read_conll(path):
    sentences, toks, tags = [], [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            if toks:
                sentences.append((toks, tags))
                toks, tags = [], []
        else:
            parts = line.split()
            toks.append(parts[0])
            tags.append(parts[-1])
    if toks:
        sentences.append((toks, tags))
    return sentences


def bio_to_spans(tags):
    spans = []
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag.startswith("B-"):
            entity_type = tag[2:]
            j = i
            while j + 1 < len(tags) and tags[j + 1] == f"I-{entity_type}":
                j += 1
            spans.append({"start": i, "end": j, "type": entity_type})
            i = j + 1
        else:
            i += 1
    return spans


def spans_to_bio(n_tokens, spans):
    tags = ["O"] * n_tokens
    for s in spans:
        try:
            i, j, t = int(s["start"]), int(s["end"]), s["type"]
        except (KeyError, ValueError, TypeError):
            continue
        if not (0 <= i <= j < n_tokens) or t not in {"PER", "LOC", "ORG", "MISC"}:
            continue
        tags[i] = f"B-{t}"
        for k in range(i + 1, j + 1):
            tags[k] = f"I-{t}"
    return tags


# ---- Prompts (unchanged from the round-1 scripts) -----------------------------------

SYSTEM_ZEROSHOT = """You are an expert in Albanian named entity recognition.
Label spans as PER (person), LOC (location), ORG (organization), or MISC
(other proper names: nationalities, events, works, etc.).
Return ONLY a JSON array, no explanation:
[{"start": <int>, "end": <int>, "type": "PER|LOC|ORG|MISC"}]
start and end are token indices, inclusive. A single-token entity has start == end."""

SYSTEM_FEWSHOT = """You are an expert in Albanian named entity recognition.
Label spans as PER (person), LOC (location), ORG (organization), or MISC
(other proper names: nationalities, events, works, etc.).
You will be shown a few labeled examples, followed by a new sentence to label.
Return ONLY a JSON array, no explanation:
[{"start": <int>, "end": <int>, "type": "PER|LOC|ORG|MISC"}]
start and end are token indices, inclusive. A single-token entity has start == end."""


def zeroshot_prompt(tokens):
    numbered = "\n".join(f"{i}\t{t}" for i, t in enumerate(tokens))
    return f"Tokens:\n{numbered}\n\nEntities:"


def format_example(tokens, spans, idx):
    numbered = "\n".join(f"{i}\t{t}" for i, t in enumerate(tokens))
    return f"Example {idx}:\nTokens:\n{numbered}\n\nEntities: {json.dumps(spans)}"


def fewshot_prompt(tokens, examples):
    ex_blocks = "\n\n".join(
        format_example(ex_toks, ex_spans, i + 1) for i, (ex_toks, ex_spans) in enumerate(examples)
    )
    numbered = "\n".join(f"{i}\t{t}" for i, t in enumerate(tokens))
    return f"{ex_blocks}\n\nNow label this sentence:\nTokens:\n{numbered}\n\nEntities:"


def parse_answer(raw):
    """Same parsing as round 1: strip a code fence, then json.loads the whole answer."""
    raw = (raw or "").strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


def call_with_deadline(fn, seconds):
    box = {}

    def target():
        try:
            box["result"] = fn()
        except Exception as e:  # passed back to the caller
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"no complete response within {seconds}s (wall-clock deadline)")
    if "error" in box:
        raise box["error"]
    return box["result"]


# ---- One request -------------------------------------------------------------------


def request_body():
    if args.backend.startswith("together"):
        # Together serves the model directly: no provider routing. A dedicated endpoint
        # is billed per minute; serverless per token. gpt-oss takes its effort level directly.
        # "off" must be explicit: Gemma 4 on Together thinks by default, hidden from the
        # content but counted in max_tokens (5 Dec: 30-94 truncated sentences per run).
        if args.reasoning in ("low", "medium", "high"):
            return {"reasoning_effort": args.reasoning}
        return {"chat_template_kwargs": {"enable_thinking": False}} if args.reasoning == "off" else {}
    body = {"usage": {"include": True}}
    if args.pin != "none":
        body["provider"] = {"order": [args.pin], "allow_fallbacks": False, "require_parameters": True}
    if args.reasoning == "none":
        pass  # older models have no reasoning; with require_parameters, sending the
        # parameter would exclude every endpoint that does not list it
    elif args.reasoning == "off":
        body["reasoning"] = {"enabled": False}
    else:
        body["reasoning"] = {"effort": args.reasoning, "exclude": True}
    return body


def tag_sentence(idx, tokens, examples):
    system = SYSTEM_FEWSHOT if examples is not None else SYSTEM_ZEROSHOT
    user = fewshot_prompt(tokens, examples) if examples is not None else zeroshot_prompt(tokens)
    rec = {"idx": idx, "retries": 0, "error": None, "backend_error_replies": 0, "failed_attempt_cost_usd": 0.0}
    for attempt in range(RETRIES + 1):
        t0 = time.time()
        try:
            resp = call_with_deadline(lambda: client.chat.completions.create(
                model=args.model,
                temperature=0,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                extra_body=request_body(),
                timeout=TIMEOUT,
            ), DEADLINE)
            rec["latency_s"] = round(time.time() - t0, 3)
            rec["provider"] = {"together": "Together (dedicated)", "together-serverless": "Together (serverless)"}.get(
                args.backend, getattr(resp, "provider", None))
            choice = resp.choices[0]
            rec["finish_reason"] = choice.finish_reason
            rec["raw"] = choice.message.content
            u = resp.usage
            if u:
                rec["prompt_tokens"] = u.prompt_tokens
                rec["completion_tokens"] = u.completion_tokens
                details = getattr(u, "completion_tokens_details", None)
                rec["reasoning_tokens"] = (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
                rec["cost_usd"] = getattr(u, "cost", 0) or 0
            if choice.finish_reason == "error":
                rec["backend_error_replies"] += 1
                rec["failed_attempt_cost_usd"] += rec.get("cost_usd", 0) or 0
                raise BackendErrorReply(f"backend returned finish_reason=error: {(rec['raw'] or '')[:120]!r}")
            rec["error"] = None
            break
        except Exception as e:
            rec["error"] = str(e)[:300]
            rec["retries"] = attempt + 1 if attempt < RETRIES else attempt
            status = getattr(e, "status_code", None)
            rec["error_status"] = status
            retryable = status is None or status in (408, 409, 429) or status >= 500
            if attempt >= RETRIES or (not retryable and attempt >= 1):
                break
            time.sleep(min(60, 5 * 2 ** attempt))
    spans, rec["json_ok"] = [], False
    if rec["error"] is None:
        try:
            parsed = parse_answer(rec["raw"])
            spans = parsed if isinstance(parsed, list) else []
            rec["json_ok"] = isinstance(parsed, list)
        except (json.JSONDecodeError, TypeError):
            pass
    return rec, spans_to_bio(len(tokens), spans)


# ---- Main ------------------------------------------------------------------------------


POOL_INFO = {}


def main():
    data = read_conll(f"../data/{args.split}.txt")
    if args.limit:
        data = data[: args.limit]
    print(f"[{TAG}] model={args.model} pin={args.pin} reasoning={args.reasoning} "
          f"max_tokens={MAX_TOKENS} sentences={len(data)}", flush=True)

    examples_for = lambda i: None
    if args.mode == "fewshot":
        train = read_conll("../data/train.txt")
        # Retrieval is deterministic, so it is computed once per split and cached; every
        # few-shot run then uses exactly the same demonstrations and no run has to load
        # LaBSE. Same model, k and cosine top-k as run_fewshot_model_tier.py.
        cache = f"../predictions/round2/retrieval_{args.split}_labse_k{K}.json"
        if os.path.exists(cache):
            topk = json.load(open(cache))["topk"]
        else:
            from sentence_transformers import SentenceTransformer, util
            full = read_conll(f"../data/{args.split}.txt")
            embedder = SentenceTransformer(EMBED_MODEL)
            tr = embedder.encode([" ".join(t) for t, _ in train], convert_to_tensor=True, batch_size=32)
            te = embedder.encode([" ".join(t) for t, _ in full], convert_to_tensor=True, batch_size=32)
            topk = util.cos_sim(te, tr).topk(K, dim=1).indices.tolist()
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache, "w") as f:
                json.dump({"embed_model": EMBED_MODEL, "k": K, "pool": "train", "split": args.split,
                           "topk": topk}, f)
        if args.pool:
            # Pool-size test: the same LaBSE cosine top-k, but only over a random subset of
            # the training sentences (drawn with --pool-seed). The full similarity matrix is
            # computed once and cached; with --pool 0 nothing here runs.
            import random
            sim_cache = f"../predictions/round2/retrieval_{args.split}_labse_cos.json"
            if os.path.exists(sim_cache):
                sim = json.load(open(sim_cache))["cos"]
            else:
                from sentence_transformers import SentenceTransformer, util
                full = read_conll(f"../data/{args.split}.txt")
                embedder = SentenceTransformer(EMBED_MODEL)
                tr = embedder.encode([" ".join(t) for t, _ in train], convert_to_tensor=True, batch_size=32)
                te = embedder.encode([" ".join(t) for t, _ in full], convert_to_tensor=True, batch_size=32)
                sim = util.cos_sim(te, tr).tolist()
                with open(sim_cache, "w") as f:
                    json.dump({"embed_model": EMBED_MODEL, "split": args.split, "cos": sim}, f)
            assert len(sim[0]) == len(train) and args.pool <= len(train)
            subset = sorted(random.Random(args.pool_seed).sample(range(len(train)), args.pool))
            topk = [sorted(subset, key=lambda j: -row[j])[:K] for row in sim]
            POOL_INFO.update(pool=args.pool, pool_seed=args.pool_seed, pool_ids=subset)
        examples_for = lambda i: [(train[j][0], bio_to_spans(train[j][1])) for j in topk[i]]
        if args.fixed:
            # Fixed examples: no retrieval, the same K random examples for every sentence.
            import random
            base = sorted(random.Random(args.pool_seed).sample(range(len(train)), args.pool)) if args.pool \
                else list(range(len(train)))
            fixed = random.Random(args.pool_seed + 1000).sample(base, K)
            POOL_INFO.update(fixed=True, pool=args.pool or len(train), pool_seed=args.pool_seed, fixed_ids=fixed)
            print(f"fixed examples (train indices): {fixed}", flush=True)
            examples_for = lambda i: [(train[j][0], bio_to_spans(train[j][1])) for j in fixed]

    gold = [tags for _, tags in data]
    pred = [None] * len(data)
    records = [None] * len(data)
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(tag_sentence, i, toks, examples_for(i)): i for i, (toks, _) in enumerate(data)}
        for n, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            records[i], pred[i] = fut.result()
            if n % 25 == 0 or n == len(data):
                print(f"[{TAG}] {n}/{len(data)}", flush=True)
    elapsed = time.time() - start

    micro = f1_score(gold, pred, average="micro")
    macro = f1_score(gold, pred, average="macro")
    report = classification_report(gold, pred, zero_division=0)
    ok = [r for r in records if r["error"] is None]
    s = lambda k: sum(r.get(k, 0) or 0 for r in ok)
    failed_cost = sum(r.get("failed_attempt_cost_usd", 0) or 0 for r in records)
    summary = {
        "tag": TAG, "model": args.model, "mode": args.mode, "split": args.split, "pin": args.pin,
        "reasoning": args.reasoning, "run": args.run, "max_tokens": MAX_TOKENS, "temperature": 0,
        "sentences": len(data), "micro_f1": round(micro, 4), "macro_f1": round(macro, 4),
        "complete": len(ok) == len(data),
        "api_errors": len(data) - len(ok), "retried_requests": sum(1 for r in records if r["retries"]),
        "json_failures": sum(1 for r in ok if not r["json_ok"]),
        "truncated": sum(1 for r in ok if r.get("finish_reason") == "length"),
        "backend_error_replies": sum(r.get("backend_error_replies", 0) for r in records),
        "providers": dict(Counter(r.get("provider") for r in ok)),
        "prompt_tokens": s("prompt_tokens"), "completion_tokens": s("completion_tokens"),
        "reasoning_tokens": s("reasoning_tokens"), "cost_usd": round(s("cost_usd") + failed_cost, 6),
        "failed_attempt_cost_usd": round(failed_cost, 6),
        "cost_per_1000_sentences_usd": round(1000 * s("cost_usd") / max(len(ok), 1), 4),
        "median_latency_s": sorted(r["latency_s"] for r in ok)[len(ok) // 2] if ok else None,
        "elapsed_s": round(elapsed, 1),
        **POOL_INFO,
    }

    os.makedirs("../logs/round2", exist_ok=True)
    os.makedirs("../predictions/round2", exist_ok=True)
    with open(f"../logs/round2/{TAG}.txt", "w", encoding="utf-8") as f:
        f.write(json.dumps(summary, indent=2) + "\n\n" + report)
    with open(f"../predictions/round2/{TAG}.json", "w", encoding="utf-8") as f:
        json.dump({"config": summary, "gold": gold, "pred": pred, "records": records}, f, ensure_ascii=False)

    print(json.dumps(summary, indent=2))
    print(report)
    errors = Counter(r["error"] for r in records if r["error"])
    if errors:
        print("Errors:", dict(errors.most_common(3)))
        print(f"WARNING: INCOMPLETE RUN, {summary['api_errors']} failed requests scored as empty. Rerun it.")


if __name__ == "__main__":
    main()
