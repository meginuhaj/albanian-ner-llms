# Do We Still Need Fine-Tuning? Open LLMs for Albanian Named Entity Recognition

Code, prompts, model predictions and logs for the paper by Megi Nuhaj and Alex Thomo
(AINA 2027, under review). The paper compares eleven open-weight LLMs, prompted zero-shot
and with five retrieved examples, against fine-tuned XLM-R, GLiNER and LoRA-fine-tuned LLMs
on the AlbNER benchmark, and tests the results for serving precision, provider routing and
test-set contamination.

## Contents

| Folder | What it holds |
|---|---|
| `scripts/` | Runners, analysis scripts and the shell scripts used for every run |
| `scripts/finetune/` | LoRA fine-tuning and dedicated endpoints on Together AI (see its README) |
| `kaggle/` | Notebook that trains XLM-R large on a free Kaggle GPU with `run_xlmr_seeds.py` |
| `data/` | AlbNER as used, the fresh test set, the contamination controls and the fine-tuning files (see `data/README.md`) |
| `predictions/round2/` | One JSON file per run: configuration, scores and every raw model answer |
| `predictions/contamination/` | Completions from the contamination probe |
| `predictions/step1_predictions/`, `step4_predictions/`, `fewshot_predictions.json` | Runs from the first round of our experiments (September 2026), used for the two models that are no longer served and for comparisons |
| `logs/` | Per-run logs (serving provider, finish reasons, token counts, cost, latency) and the analysis outputs |

## Prompts

The prompts are defined in `scripts/run_llm_ner.py`. The exact messages sent for every test
sentence, zero-shot and with the five retrieved examples, are in `data/lora/test_zeroshot.jsonl`
and `data/lora/test_fewshot.jsonl`. The retrieved examples (LaBSE, cosine similarity) are
cached in `predictions/round2/retrieval_*.json`.

## Reproducing the numbers

Python 3.11 and `pip install -r requirements.txt`. Run everything from inside `scripts/`.

The analysis uses only the saved predictions and makes no API calls:

```bash
cd scripts
python bootstrap_round2.py        # all paired bootstrap comparisons
python analyze_round2_errors.py   # error types, per-type F1, seen/unseen recall
python bootstrap_seen_unseen.py
python bootstrap_finetune.py
python analyze_pool_size.py
python analyze_reasoning20b.py
python analyze_fresh.py
python analyze_contamination.py
python make_tables.py             # writes paper/tables/
python make_figures.py            # writes paper/figures/
```

Outputs go to `logs/round2/`, `logs/contamination/` and `predictions/round2/`.

Rerunning the models needs an OpenRouter key in a `.env` file (`OPENROUTER_API_KEY=...`) and
costs money. The shell scripts in `scripts/` (`round2_test_runs.sh`, `pool_size_runs.sh`,
`fresh_runs.sh`, `contamination_runs.sh`, ...) list every run with its model, provider pin and
reasoning setting. Models, providers and prices change over time; the paper describes them
as served in December 2026, and the logs record the provider and cost of every request.

## Licence

Code: MIT (see `LICENSE`). Data: see `data/README.md`. AlbNER is CC BY 4.0; the fresh test
set and the other Wikipedia-derived files are CC BY-SA 4.0.
