"""Supervisor-requested fix: GLiNER's
label-wording and threshold were originally swept directly on data/test.txt
(see the comment in run_gliner.py) -- selecting a configuration based on
test-set performance is a real methodology gap, even though the effect here
is a prompt/label choice rather than gradient-based training. This script
redoes that sweep on data/dev.txt only, so the final choice is made without
ever looking at test. run_gliner.py is then re-run once on test with
whatever configuration wins here.
"""
import warnings
import itertools
from gliner import GLiNER
from seqeval.metrics import f1_score

warnings.filterwarnings("ignore")

MODEL = "urchade/gliner_multi-v2.1"

# Candidate MISC label wordings -- the original ad-hoc sweep (never preserved
# in code, only its winning choice was) compared the bare word against the
# current descriptive phrasing. Re-tested here on dev, plus two more
# reasonable candidates to make this an honest small sweep rather than a
# re-confirmation of one already-known answer.
MISC_CANDIDATES = [
    "miscellaneous",
    "nationality, event, or title of a work",
    "other proper name",
    "nationality or event",
]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6]

FIXED_LABELS = ["person", "location", "organization"]
LABEL_TO_TAG = {
    "person": "PER",
    "location": "LOC",
    "organization": "ORG",
}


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


def build_text_with_offsets(tokens):
    text = ""
    offsets = []
    for i, tok in enumerate(tokens):
        if i > 0:
            text += " "
        start = len(text)
        text += tok
        offsets.append((start, len(text)))
    return text, offsets


def entities_to_bio(n_tokens, offsets, entities, label_to_tag):
    tags = ["O"] * n_tokens
    for ent in entities:
        tag = label_to_tag.get(ent["label"].lower())
        if tag is None:
            continue
        e_start, e_end = ent["start"], ent["end"]
        token_idxs = [i for i, (s, e) in enumerate(offsets) if s < e_end and e > e_start]
        if not token_idxs:
            continue
        tags[token_idxs[0]] = f"B-{tag}"
        for i in token_idxs[1:]:
            tags[i] = f"I-{tag}"
    return tags


print(f"Loading GLiNER model ({MODEL})...")
model = GLiNER.from_pretrained(MODEL)

dev_sentences = read_conll("../data/dev.txt")
print(f"Loaded {len(dev_sentences)} dev sentences for the sweep.\n")

# Pre-tokenize once; re-used across every (label, threshold) combination.
prepped = [(tokens, gold, *build_text_with_offsets(tokens)) for tokens, gold in dev_sentences]

results = []
for misc_label, threshold in itertools.product(MISC_CANDIDATES, THRESHOLDS):
    labels = FIXED_LABELS + [misc_label]
    label_to_tag = dict(LABEL_TO_TAG)
    label_to_tag[misc_label.lower()] = "MISC"

    gold_tags, pred_tags = [], []
    for tokens, gold, text, offsets in prepped:
        entities = model.predict_entities(text, labels, threshold=threshold)
        pred = entities_to_bio(len(tokens), offsets, entities, label_to_tag)
        gold_tags.append(gold)
        pred_tags.append(pred)

    micro = f1_score(gold_tags, pred_tags, average="micro")
    macro = f1_score(gold_tags, pred_tags, average="macro")
    results.append((misc_label, threshold, micro, macro))
    print(f"MISC label={misc_label!r:45s} threshold={threshold}  micro F1={micro:.4f}  macro F1={macro:.4f}")

results.sort(key=lambda r: r[2], reverse=True)
best_label, best_threshold, best_micro, best_macro = results[0]

print("\n=== Best on dev (by micro F1) ===")
print(f"MISC label: {best_label!r}   threshold: {best_threshold}")
print(f"Dev micro F1: {best_micro:.4f}   Dev macro F1: {best_macro:.4f}")

with open("../logs/evaluation_log_gliner_dev_sweep.txt", "w", encoding="utf-8") as f:
    f.write("GLiNER label-wording + threshold sweep, run on data/dev.txt only "
            "(supervisor-requested fix)\n\n")
    for misc_label, threshold, micro, macro in sorted(results, key=lambda r: -r[2]):
        f.write(f"MISC label={misc_label!r:45s} threshold={threshold}  micro F1={micro:.4f}  macro F1={macro:.4f}\n")
    f.write(f"\nBest on dev: label={best_label!r} threshold={best_threshold} "
            f"micro F1={best_micro:.4f} macro F1={best_macro:.4f}\n")

print("\nFull sweep results saved to ../logs/evaluation_log_gliner_dev_sweep.txt")
