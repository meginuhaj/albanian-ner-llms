"""XLM-R base (three seeds) on the fresh test set (Step 3). No training.

Loads each saved seed model (~/albner-models via ../models/xlmr_model/seeds/xlmr-base_seedN/final),
first re-predicts the AlbNER test set and checks that micro F1 matches the saved
predictions/round2/xlmr/xlmr-base_seedN.json (so the right model is loaded), then predicts
data/fresh.txt. The XLM-R large seed models were trained on Kaggle and not kept, so only
base is run here. Prediction code as in xlmr_predict.py (first sub-token per word).

Output: predictions/round2/fresh/xlmr-base_seedN_fresh.json, logs/round2/fresh_xlmr.txt
Usage, from inside scripts/:  python xlmr_predict_fresh.py
"""
import json, os
import numpy as np
from datasets import Dataset
from seqeval.metrics import f1_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)

LABELS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]
L2I = {t: i for i, t in enumerate(LABELS)}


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


def predict(model_dir, sents):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    ds = Dataset.from_dict({"tokens": [t for t, _ in sents], "ner_tags": [[L2I[x] for x in g] for _, g in sents]})

    def align(batch):
        enc = tok(batch["tokens"], truncation=True, is_split_into_words=True)
        labs = []
        for i, lab in enumerate(batch["ner_tags"]):
            prev, row = None, []
            for w in enc.word_ids(batch_index=i):
                row.append(-100 if w is None or w == prev else lab[w]); prev = w
            labs.append(row)
        enc["labels"] = labs
        return enc

    enc = ds.map(align, batched=True, remove_columns=ds.column_names)
    tr = Trainer(model=model, args=TrainingArguments(output_dir="/tmp/xlmr_fresh_scratch", per_device_eval_batch_size=16,
                                                     use_cpu=True, report_to="none"),
                 processing_class=tok, data_collator=DataCollatorForTokenClassification(tok))
    out = tr.predict(enc)
    preds = np.argmax(out.predictions, axis=2)
    gold, pred = [], []
    for pr, gr in zip(preds, out.label_ids):
        gold.append([LABELS[g] for p, g in zip(pr, gr) if g != -100])
        pred.append([LABELS[p] for p, g in zip(pr, gr) if g != -100])
    assert all(len(g) == len(t) for g, (t, _) in zip(gold, sents)), "truncation dropped tokens"
    return gold, pred


test, fresh = read_conll("../data/test.txt"), read_conll("../data/fresh.txt")
os.makedirs("../predictions/round2/fresh", exist_ok=True)
lines = [__doc__.split("\n")[0]]
for s in (1, 2, 3):
    md = f"../models/xlmr_model/seeds/xlmr-base_seed{s}/final"
    saved = json.load(open(f"../predictions/round2/xlmr/xlmr-base_seed{s}.json"))["config"]["micro_f1"]
    g, p = predict(md, test)
    t_f1 = f1_score(g, p, average="micro")
    assert abs(t_f1 - saved) < 5e-4, (s, t_f1, saved)
    g, p = predict(md, fresh)
    f_f1, f_ma = f1_score(g, p, average="micro"), f1_score(g, p, average="macro")
    cfg = {"model": f"xlmr-base_seed{s}", "split": "fresh", "sentences": len(fresh), "micro_f1": round(f_f1, 4),
           "macro_f1": round(f_ma, 4), "test_micro_f1_check": round(t_f1, 4)}
    json.dump({"config": cfg, "gold": g, "pred": p}, open(f"../predictions/round2/fresh/xlmr-base_seed{s}_fresh.json", "w"))
    lines.append(f"seed {s}: AlbNER test {t_f1:.4f} (saved {saved}), fresh micro {f_f1:.4f} macro {f_ma:.4f}")
open("../logs/round2/fresh_xlmr.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
