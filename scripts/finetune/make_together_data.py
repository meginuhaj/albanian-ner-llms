"""Build Together AI fine-tuning files from the AlbNER train and dev splits.

Each example is one conversation in the exact zero-shot format of run_llm_ner.py:
system = SYSTEM_ZEROSHOT, user = zeroshot_prompt(tokens), assistant = the gold spans
as the same JSON the runner parses. The prompt text is read from run_llm_ner.py itself,
so the fine-tuning data cannot drift from the prompts used at test time.

Run from scripts/:  python finetune/make_together_data.py
Writes data/finetune/train_zeroshot.jsonl and dev_zeroshot.jsonl. The test split is
never read.
"""
import ast
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNNER = os.path.join(ROOT, "scripts", "run_llm_ner.py")
OUT = os.path.join(ROOT, "data", "finetune")

# Take SYSTEM_ZEROSHOT and the helper functions verbatim from the runner (it parses
# command-line arguments at import, so it cannot simply be imported).
src = open(RUNNER, encoding="utf-8").read()
tree = ast.parse(src)
wanted = {"SYSTEM_ZEROSHOT", "read_conll", "bio_to_spans", "zeroshot_prompt"}
ns = {"json": json}
for node in tree.body:
    names = set()
    if isinstance(node, ast.Assign):
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
    elif isinstance(node, ast.FunctionDef):
        names = {node.name}
    if names & wanted:
        exec(compile(ast.Module(body=[node], type_ignores=[]), RUNNER, "exec"), ns)
missing = wanted - set(ns)
assert not missing, missing


def convert(split):
    sents = ns["read_conll"](os.path.join(ROOT, "data", f"{split}.txt"))
    path = os.path.join(OUT, f"{split}_zeroshot.jsonl")
    n_ent = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for toks, tags in sents:
            spans = ns["bio_to_spans"](tags)
            n_ent += len(spans)
            rec = {"messages": [
                {"role": "system", "content": ns["SYSTEM_ZEROSHOT"]},
                {"role": "user", "content": ns["zeroshot_prompt"](toks)},
                {"role": "assistant", "content": json.dumps(spans)},
            ]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{split}: {len(sents)} sentences, {n_ent} entities -> {os.path.relpath(path, ROOT)}")


os.makedirs(OUT, exist_ok=True)
convert("train")
convert("dev")
