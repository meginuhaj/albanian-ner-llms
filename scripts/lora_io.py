"""Prompt export and scoring for the LoRA fine-tuning runs (Alex, Together AI).

The prompts, the span format, the JSON parsing and the span-to-BIO mapping are taken
from run_llm_ner.py itself (its source is parsed, not copied), so fine-tuned models are
prompted and scored exactly like the prompted runs in Table 1.

  python lora_io.py export
      Writes ../data/lora/: train.jsonl (500) and dev.jsonl (100) with system, user and
      assistant messages (zero-shot prompt; the answer is the gold spans in the same JSON
      format as the few-shot examples; only "messages", as Together's fine-tuning format
      expects), and test_zeroshot.jsonl and test_fewshot.jsonl (300 each, system and user
      only, plus "idx", the sentence index; few-shot uses the same cached LaBSE examples as
      every main run).

  python lora_io.py score --input OUTPUTS.jsonl --name gemma4-31b-lora --mode zeroshot [--seed 1]
      OUTPUTS.jsonl: one line per test sentence, {"idx": <int>, "raw": "<model answer>"},
      optional "prompt_tokens", "completion_tokens", "cost_usd". All 300 indices must be
      present once. Writes ../predictions/round2/lora/<name>_<mode>_test_s<seed>.json in the
      same format as the main runs (config, gold, pred, records) and a log in
      ../logs/round2/lora/.

  python lora_io.py selftest
      Re-parses the raw answers saved in every main round-2 run and checks that the
      predictions come out identical.
"""
import ast, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "run_llm_ner.py"), encoding="utf-8").read()
WANT = {"read_conll", "bio_to_spans", "spans_to_bio", "zeroshot_prompt", "format_example",
        "fewshot_prompt", "parse_answer", "SYSTEM_ZEROSHOT", "SYSTEM_FEWSHOT", "K"}
_ns = {"json": json}
for node in ast.parse(SRC).body:
    names = ({node.name} if isinstance(node, ast.FunctionDef) else
             {t.id for t in node.targets if isinstance(t, ast.Name)} if isinstance(node, ast.Assign) else set())
    if names & WANT:
        exec(compile(ast.Module([node], []), "run_llm_ner.py", "exec"), _ns)
missing = WANT - set(_ns)
assert not missing, missing
globals().update({k: _ns[k] for k in WANT})

D = os.path.join(HERE, "..", "data")
P2 = os.path.join(HERE, "..", "predictions", "round2")


def spans_from_raw(raw):
    """Exactly the run_llm_ner.py logic: parse, keep a list, otherwise no spans."""
    try:
        parsed = parse_answer(raw)
        return (parsed if isinstance(parsed, list) else []), isinstance(parsed, list)
    except (json.JSONDecodeError, TypeError):
        return [], False


def export():
    out = os.path.join(D, "lora")
    os.makedirs(out, exist_ok=True)
    for split in ("train", "dev"):
        with open(f"{out}/{split}.jsonl", "w", encoding="utf-8") as f:
            for i, (toks, tags) in enumerate(read_conll(f"{D}/{split}.txt")):
                f.write(json.dumps({"messages": [
                    {"role": "system", "content": SYSTEM_ZEROSHOT},
                    {"role": "user", "content": zeroshot_prompt(toks)},
                    {"role": "assistant", "content": json.dumps(bio_to_spans(tags))}]}, ensure_ascii=False) + "\n")
    test = read_conll(f"{D}/test.txt")
    train = read_conll(f"{D}/train.txt")
    topk = json.load(open(f"{P2}/retrieval_test_labse_k{K}.json"))["topk"]
    with open(f"{out}/test_zeroshot.jsonl", "w", encoding="utf-8") as f:
        for i, (toks, _) in enumerate(test):
            f.write(json.dumps({"idx": i, "messages": [{"role": "system", "content": SYSTEM_ZEROSHOT},
                                {"role": "user", "content": zeroshot_prompt(toks)}]}, ensure_ascii=False) + "\n")
    with open(f"{out}/test_fewshot.jsonl", "w", encoding="utf-8") as f:
        for i, (toks, _) in enumerate(test):
            ex = [(train[j][0], bio_to_spans(train[j][1])) for j in topk[i]]
            f.write(json.dumps({"idx": i, "messages": [{"role": "system", "content": SYSTEM_FEWSHOT},
                                {"role": "user", "content": fewshot_prompt(toks, ex)}]}, ensure_ascii=False) + "\n")
    print("wrote", sorted(os.listdir(out)))


def score(path, name, mode, seed):
    from seqeval.metrics import classification_report, f1_score
    test = read_conll(f"{D}/test.txt")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    idx = [r["idx"] for r in rows]
    assert sorted(idx) == list(range(len(test))), "need every test index 0..299 exactly once"
    by = {r["idx"]: r for r in rows}
    gold, pred, records = [], [], []
    for i, (toks, tags) in enumerate(test):
        r = by[i]
        spans, ok = spans_from_raw(r.get("raw"))
        gold.append(tags)
        pred.append(spans_to_bio(len(toks), spans))
        records.append({"idx": i, "raw": r.get("raw"), "json_ok": ok, "error": None,
                        **{k: r[k] for k in ("prompt_tokens", "completion_tokens", "cost_usd") if k in r}})
    s = lambda k: sum(x.get(k, 0) or 0 for x in records)
    tag = f"{name}_{mode}_test_s{seed}"
    cfg = {"tag": tag, "model": name, "mode": mode, "split": "test", "pin": "together (LoRA)",
           "run": seed, "sentences": len(test), "complete": True,
           "micro_f1": round(f1_score(gold, pred, average="micro"), 4),
           "macro_f1": round(f1_score(gold, pred, average="macro"), 4),
           "json_failures": sum(not x["json_ok"] for x in records),
           "prompt_tokens": s("prompt_tokens"), "completion_tokens": s("completion_tokens"),
           "cost_usd": round(s("cost_usd"), 6),
           "cost_per_1000_sentences_usd": round(1000 * s("cost_usd") / len(test), 4),
           "source_file": os.path.basename(path)}
    for sub in ("predictions", "logs"):
        os.makedirs(os.path.join(HERE, "..", sub, "round2", "lora"), exist_ok=True)
    json.dump({"config": cfg, "gold": gold, "pred": pred, "records": records},
              open(f"{P2}/lora/{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
    rep = classification_report(gold, pred, zero_division=0)
    open(os.path.join(HERE, "..", "logs", "round2", "lora", f"{tag}.txt"), "w").write(json.dumps(cfg, indent=2) + "\n\n" + rep)
    print(json.dumps(cfg, indent=2)); print(rep)


def selftest():
    files = [f for f in sorted(glob.glob(f"{P2}/*_r[123].json")) if "pool" not in f]
    n = 0
    for f in files:
        d = json.load(open(f))
        if d["config"].get("sentences") != 300:
            continue
        test = read_conll(f"{D}/{d['config']['split']}.txt")
        for i, (toks, _) in enumerate(test):
            r = d["records"][i]
            spans, _ = spans_from_raw(r.get("raw")) if r.get("error") is None else ([], False)
            assert spans_to_bio(len(toks), spans) == d["pred"][i], (f, i)
        n += 1
    print(f"selftest: predictions reproduced exactly in {n} saved runs")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export()
    elif cmd == "selftest":
        selftest()
    elif cmd == "score":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd"); ap.add_argument("--input", required=True); ap.add_argument("--name", required=True)
        ap.add_argument("--mode", choices=["zeroshot", "fewshot"], required=True); ap.add_argument("--seed", type=int, default=1)
        a = ap.parse_args()
        score(a.input, a.name, a.mode, a.seed)
    else:
        print(__doc__)
