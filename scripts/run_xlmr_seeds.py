"""Fine-tune XLM-R on AlbNER train with a given seed and model size (RQ2).

The earlier baseline (run_xlmr.py) is XLM-R base with one seed (42). This script repeats
it with other seeds, and optionally with XLM-R large, so the paper can report the
fine-tuned baseline as a mean over seeds. Hyperparameters are unchanged from
run_xlmr.py: lr 2e-5, batch 16, up to 20 epochs, 64 warmup steps (10%), weight decay
0.01, best epoch chosen on dev F1, early stopping after 3 epochs without improvement.

Runs on CPU by default: Trainer's Apple-GPU (MPS) path silently stops the weights from
updating (see run_xlmr.py). On a CUDA machine (e.g. a Colab GPU for XLM-R large, which
does not fit in 8 GB) it uses the GPU automatically.

Output:
  predictions/round2/xlmr/<name>_seed<n>.json   test gold/pred and config with micro/macro F1
  logs/round2/xlmr/<name>_seed<n>.txt           summary and classification report
  models/xlmr_model/seeds/<name>_seed<n>/final  the best model (gitignored), for scoring
                                                other test sets later

Usage, from inside scripts/:
  python run_xlmr_seeds.py --seed 1                 # XLM-R base
  python run_xlmr_seeds.py --seed 1 --large         # XLM-R large
  python run_xlmr_seeds.py --seed 1 --smoke         # a few steps, to test the code
  add --predict-file ../data/contamination/fresh_to_annotate.tsv to also tag the fresh
  sentences (written to predictions/round2/xlmr/<name>_seed<n>_fresh_pred.json)
"""
import argparse, json, os, shutil, time

import numpy as np
import torch
from datasets import Dataset
from seqeval.metrics import classification_report, f1_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--large", action="store_true", help="xlm-roberta-large instead of base")
ap.add_argument("--smoke", action="store_true", help="train for a few steps only")
ap.add_argument("--predict-file", default=None,
                help="also tag an unlabelled token file (token<TAB>tag lines, '# id' line before each "
                     "sentence), e.g. ../data/contamination/fresh_to_annotate.tsv; tags are predictions only")
ap.add_argument("--no-save-model", action="store_true", help="do not keep the trained model on disk")
args = ap.parse_args()

MODEL = "xlm-roberta-large" if args.large else "xlm-roberta-base"
NAME = ("xlmr-large" if args.large else "xlmr-base") + ("-smoke" if args.smoke else "")
TAG = f"{NAME}_seed{args.seed}"
LABELS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]
L2I = {t: i for i, t in enumerate(LABELS)}
I2L = dict(enumerate(LABELS))
set_seed(args.seed)


def read_conll(path):
    out, toks, tags = [], [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            if toks:
                out.append((toks, tags))
                toks, tags = [], []
        else:
            parts = line.split()
            toks.append(parts[0])
            tags.append(parts[-1])
    if toks:
        out.append((toks, tags))
    return out


def to_ds(sents):
    return Dataset.from_dict({"tokens": [t for t, _ in sents], "ner_tags": [[L2I[x] for x in g] for _, g in sents]})


train, dev, test = (read_conll(f"../data/{s}.txt") for s in ("train", "dev", "test"))
if args.smoke:
    train, dev, test = train[:32], dev[:16], test[:16]
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForTokenClassification.from_pretrained(MODEL, num_labels=len(LABELS), id2label=I2L, label2id=L2I)


def align(batch):
    enc = tok(batch["tokens"], truncation=True, is_split_into_words=True)
    labels = []
    for i, lab in enumerate(batch["ner_tags"]):
        prev, ids = None, []
        for w in enc.word_ids(batch_index=i):
            ids.append(-100 if w is None or w == prev else lab[w])
            prev = w
        labels.append(ids)
    enc["labels"] = labels
    return enc


ds = {k: to_ds(v).map(align, batched=True, remove_columns=["tokens", "ner_tags"])
      for k, v in (("train", train), ("dev", dev), ("test", test))}


def to_tags(preds, label_ids):
    p = np.argmax(preds, axis=2)
    gold, pred = [], []
    for pr, gr in zip(p, label_ids):
        gold.append([I2L[g] for g in gr if g != -100])
        pred.append([I2L[x] for x, g in zip(pr, gr) if g != -100])
    return gold, pred


def metrics(ev):
    g, p = to_tags(*ev)
    return {"f1": f1_score(g, p, average="micro")}


out_dir = f"../models/xlmr_model/seeds/{TAG}"
cuda = torch.cuda.is_available()
targs = TrainingArguments(
    output_dir=out_dir, use_cpu=not cuda, fp16=cuda and args.large,
    # save_only_model: checkpoints hold the weights only, not the optimizer state (about 1 GB
    # instead of 3 GB for base). It doesn't change training; the optimizer state is only needed
    # to resume an interrupted run. Added after seed 3 of base filled the laptop's disk.
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, save_only_model=True,
    load_best_model_at_end=True, metric_for_best_model="f1",
    learning_rate=2e-5, per_device_train_batch_size=16, per_device_eval_batch_size=16,
    num_train_epochs=1 if args.smoke else 20, max_steps=4 if args.smoke else -1,
    warmup_steps=0 if args.smoke else 64, weight_decay=0.01, seed=args.seed,
    logging_steps=10, report_to="none", disable_tqdm=True,
)
trainer = Trainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["dev"],
                  processing_class=tok, data_collator=DataCollatorForTokenClassification(tok),
                  compute_metrics=metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
t0 = time.time()
trainer.train()
dev_f1 = trainer.evaluate()["eval_f1"]
res = trainer.predict(ds["test"])
gold, pred = to_tags(res.predictions, res.label_ids)
summary = {"tag": TAG, "model": MODEL, "seed": args.seed, "device": "cuda" if cuda else "cpu",
           "best_checkpoint": trainer.state.best_model_checkpoint, "epochs_run": trainer.state.epoch,
           "dev_micro_f1": round(dev_f1, 4), "micro_f1": round(f1_score(gold, pred, average="micro"), 4),
           "macro_f1": round(f1_score(gold, pred, average="macro"), 4),
           "train_minutes": round((time.time() - t0) / 60, 1),
           "hyperparameters": {"lr": 2e-5, "batch": 16, "max_epochs": 20, "warmup_steps": 64,
                               "weight_decay": 0.01, "early_stopping_patience": 3}}
for d in ("../predictions/round2/xlmr", "../logs/round2/xlmr"):
    os.makedirs(d, exist_ok=True)
json.dump({"config": summary, "gold": gold, "pred": pred},
          open(f"../predictions/round2/xlmr/{TAG}.json", "w", encoding="utf-8"))
open(f"../logs/round2/xlmr/{TAG}.txt", "w", encoding="utf-8").write(
    json.dumps(summary, indent=2) + "\n\n" + classification_report(gold, pred, zero_division=0))
if args.predict_file:
    ids, sents, cur, cid = [], [], [], None
    for line in open(args.predict_file, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# "):
            cid = line[2:].strip()
        elif not line.strip():
            if cur:
                ids.append(cid)
                sents.append(cur)
                cur = []
        else:
            cur.append(line.split("\t")[0])
    if cur:
        ids.append(cid)
        sents.append(cur)
    pds = Dataset.from_dict({"tokens": sents, "ner_tags": [[0] * len(t) for t in sents]})
    pds = pds.map(align, batched=True, remove_columns=["tokens", "ner_tags"])
    pres = trainer.predict(pds)
    _, ppred = to_tags(pres.predictions, pres.label_ids)
    assert all(len(p) == len(t) for p, t in zip(ppred, sents)), "token/prediction length mismatch"
    json.dump({"config": summary, "source_file": os.path.basename(args.predict_file),
               "ids": ids, "tokens": sents, "pred": ppred},
              open(f"../predictions/round2/xlmr/{TAG}_fresh_pred.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"tagged {len(sents)} sentences from {args.predict_file}")
if not args.no_save_model:
    trainer.save_model(f"{out_dir}/final")
    tok.save_pretrained(f"{out_dir}/final")
for d in os.listdir(out_dir):  # keep only the best model, not the epoch checkpoints
    if d.startswith("checkpoint-"):
        shutil.rmtree(os.path.join(out_dir, d))
print(json.dumps(summary, indent=2))
