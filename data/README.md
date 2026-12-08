# Data

| File | Contents | Source | Licence |
|---|---|---|---|
| `train.txt`, `dev.txt`, `test.txt` | AlbNER, official splits (500 / 100 / 300 sentences), CoNLL format, as used in the paper | Çano, *AlbNER Named Entity Recognition in Albanian*, LINDAT/CLARIAH-CZ, 2023, <http://hdl.handle.net/11234/1-5214>; paper: [arXiv:2309.08741](https://arxiv.org/abs/2309.08741) | CC BY 4.0 |
| `fresh.txt` | Fresh test set: 100 sentences, 195 entities, CoNLL format | Albanian Wikipedia articles created between 1 October and 4 December 2026; labelled by the first author | CC BY-SA 4.0 |
| `contamination/fresh_annotated.tsv` | The same 100 sentences and labels, one token per line | as above | CC BY-SA 4.0 |
| `contamination/fresh_to_annotate.tsv` | The 100 sentences before labelling | as above | CC BY-SA 4.0 |
| `contamination/control_sqwiki.jsonl` | The 100 sentences with their article title, page ID, creation time and creator (the control for the contamination probe) | Albanian Wikipedia | CC BY-SA 4.0 |
| `contamination/positive_udhr.jsonl` | 58 sentences of the Albanian (Tosk) Universal Declaration of Human Rights (the probe's positive control) | [OHCHR UDHR translations](https://www.ohchr.org/en/human-rights/universal-declaration/universal-declaration-human-rights/about-universal-declaration-human-rights-translation-project), via [UDHR in XML](https://github.com/eric-muller/udhr) | Reproduced with reference to OHCHR, as OHCHR asks |
| `contamination/albner_conventions.md` | The labelling conventions, written down from AlbNER's training and development data before the fresh set was labelled | this work | CC BY 4.0 |
| `finetune/`, `lora/` | AlbNER sentences as chat-formatted prompts and answers for LoRA fine-tuning and testing | derived from AlbNER | CC BY 4.0 |

The fresh set was labelled in AlbNER's scheme (PER, LOC, ORG, MISC), following
`contamination/albner_conventions.md`, without model suggestions. It was labelled by one
annotator.

The files in `predictions/` and `logs/` contain sentences from these datasets, which keep
their licences.
