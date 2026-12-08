import warnings
import json
from gliner import GLiNER
from seqeval.metrics import classification_report, f1_score

warnings.filterwarnings("ignore")

# Pin the exact model ID for reproducibility. Multilingual checkpoint since
# Albanian is not covered by the English-only GLiNER releases.
MODEL = "urchade/gliner_multi-v2.1"

# Zero-shot label set. GLiNER matches free-text labels rather than fixed
# class IDs, so we spell out the four AlbNER categories and map the model's
# returned label text back onto the short BIO tag names. The MISC label is
# spelled out descriptively rather than as the bare word "miscellaneous".
#
# Both the MISC wording and the threshold below were originally chosen by an
# ad-hoc sweep run directly on data/test.txt -- a real methodology gap
# flagged in supervisor review: selecting a
# configuration based on test-set performance risks reporting an optimistic
# number. Redone properly in scripts/gliner_dev_sweep.py, on data/dev.txt
# only (100 sentences, 4 label wordings x 4 thresholds = 16 configs). Dev
# confirmed the same MISC wording (still the clear winner: dev micro F1
# 0.6417 vs. 0.5539-0.6011 for the alternatives at their own best threshold)
# but selected threshold=0.6, not 0.5 -- the threshold had never actually
# been swept before, just left at its default. See
# logs/evaluation_log_gliner_dev_sweep.txt for the full sweep.
LABELS = ["person", "location", "organization", "nationality, event, or title of a work"]
LABEL_TO_TAG = {
    "person": "PER",
    "location": "LOC",
    "organization": "ORG",
    "nationality, event, or title of a work": "MISC",
}


def read_conll(path):
    """Returns [(tokens, tags), ...] for each sentence."""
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


def build_text_with_offsets(tokens):
    """Joins tokens with single spaces, tracking each token's char span so
    GLiNER's character-offset predictions can be mapped back to tokens."""
    text = ""
    offsets = []
    for i, tok in enumerate(tokens):
        if i > 0:
            text += " "
        start = len(text)
        text += tok
        offsets.append((start, len(text)))
    return text, offsets


def entities_to_bio(n_tokens, offsets, entities):
    """Converts GLiNER's char-span predictions into BIO tags aligned with
    the original tokens."""
    tags = ["O"] * n_tokens
    for ent in entities:
        tag = LABEL_TO_TAG.get(ent["label"].lower())
        if tag is None:
            continue
        e_start, e_end = ent["start"], ent["end"]
        token_idxs = [
            i for i, (s, e) in enumerate(offsets) if s < e_end and e > e_start
        ]
        if not token_idxs:
            continue
        tags[token_idxs[0]] = f"B-{tag}"
        for i in token_idxs[1:]:
            tags[i] = f"I-{tag}"
    return tags


print(f"Loading GLiNER model ({MODEL})...")
model = GLiNER.from_pretrained(MODEL)

dataset_path = "../data/test.txt"
parsed_sentences = read_conll(dataset_path)
print(f"Successfully loaded {len(parsed_sentences)} sentences from {dataset_path}.")

gold_tags = []
pred_tags = []

print(f"\nRunning zero-shot GLiNER inference across all {len(parsed_sentences)} sentences...")

for idx, (tokens, gold) in enumerate(parsed_sentences):
    text, offsets = build_text_with_offsets(tokens)
    entities = model.predict_entities(text, LABELS, threshold=0.6)
    pred = entities_to_bio(len(tokens), offsets, entities)

    gold_tags.append(gold)
    pred_tags.append(pred)

    completed = idx + 1
    if completed % 25 == 0 or completed == len(parsed_sentences):
        print(f"Completed {completed}/{len(parsed_sentences)} sentences...")

# Generate the final report string (micro avg from seqeval's default report,
# plus an explicit macro F1 alongside it)
micro_f1 = f1_score(gold_tags, pred_tags, average="micro")
macro_f1 = f1_score(gold_tags, pred_tags, average="macro")
report_output = classification_report(gold_tags, pred_tags)

print(f"\nMicro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print("\n--- Final Classification Report ---")
print(report_output)

# Save the final report to the log file
with open("../logs/evaluation_log_gliner.txt", "w", encoding="utf-8") as f:
    f.write(report_output)
    f.write(f"\nmicro F1: {micro_f1:.4f}\n")
    f.write(f"macro F1: {macro_f1:.4f}\n")

with open("../predictions/step1_predictions/preds_gliner.json", "w", encoding="utf-8") as f:
    json.dump({"gold": gold_tags, "pred": pred_tags}, f)

print("\nResults successfully saved to ../logs/evaluation_log_gliner.txt")
print("Per-sentence predictions saved to ../predictions/step1_predictions/preds_gliner.json")
