"""Inference-only script: loads the already fine-tuned XLM-R model from
../models/xlmr_model/final and runs it on ../data/test.txt to get per-sentence predictions,
without retraining. Used to produce the prediction data needed for a
bootstrap CI comparison against GLiNER/few-shot, which run_xlmr.py's
original training run didn't save."""
import json
import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer, TrainingArguments
from seqeval.metrics import classification_report, f1_score

MODEL_DIR = "../models/xlmr_model/final"

LABELS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]
LABEL2ID = {tag: i for i, tag in enumerate(LABELS)}
ID2LABEL = {i: tag for i, tag in enumerate(LABELS)}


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


def to_dataset(sentences):
    return Dataset.from_dict({
        "tokens": [toks for toks, _ in sentences],
        "ner_tags": [[LABEL2ID[t] for t in tags] for _, tags in sentences],
    })


def tokenize_and_align_labels(batch, tokenizer):
    tokenized = tokenizer(batch["tokens"], truncation=True, is_split_into_words=True)
    all_labels = []
    for i, labels in enumerate(batch["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_word_id = None
        label_ids = []
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            elif word_id != prev_word_id:
                label_ids.append(labels[word_id])
            else:
                label_ids.append(-100)
            prev_word_id = word_id
        all_labels.append(label_ids)
    tokenized["labels"] = all_labels
    return tokenized


def align_predictions(predictions, label_ids):
    preds = np.argmax(predictions, axis=2)
    gold_out, pred_out = [], []
    for pred_row, gold_row in zip(preds, label_ids):
        gold_sent, pred_sent = [], []
        for p, g in zip(pred_row, gold_row):
            if g == -100:
                continue
            gold_sent.append(ID2LABEL[g])
            pred_sent.append(ID2LABEL[p])
        gold_out.append(gold_sent)
        pred_out.append(pred_sent)
    return gold_out, pred_out


print("Loading ../data/test.txt...")
test_sentences = read_conll("../data/test.txt")
test_ds = to_dataset(test_sentences)

print(f"Loading fine-tuned model from {MODEL_DIR}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)

tokenized_test = test_ds.map(
    lambda b: tokenize_and_align_labels(b, tokenizer), batched=True, remove_columns=test_ds.column_names
)
data_collator = DataCollatorForTokenClassification(tokenizer)

# Inference only -- no training args that matter beyond batch size/device.
args = TrainingArguments(output_dir="/tmp/xlmr_predict_scratch", per_device_eval_batch_size=16, use_cpu=True, report_to="none")
trainer = Trainer(model=model, args=args, processing_class=tokenizer, data_collator=data_collator)

print("Running inference on the 300-sentence test split...")
output = trainer.predict(tokenized_test)
gold_tags, pred_tags = align_predictions(output.predictions, output.label_ids)

micro_f1 = f1_score(gold_tags, pred_tags, average="micro")
macro_f1 = f1_score(gold_tags, pred_tags, average="macro")
report_output = classification_report(gold_tags, pred_tags)

print(f"\nMicro F1: {micro_f1:.4f}  (sanity check vs. ../logs/evaluation_log_xlmr.txt's 0.7662)")
print(f"Macro F1: {macro_f1:.4f}  (sanity check vs. ../logs/evaluation_log_xlmr.txt's 0.7282)")
print(report_output)

with open("../predictions/step1_predictions/preds_xlmr.json", "w", encoding="utf-8") as f:
    json.dump({"gold": gold_tags, "pred": pred_tags}, f)

print("Per-sentence predictions saved to ../predictions/step1_predictions/preds_xlmr.json")
