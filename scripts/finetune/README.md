# LoRA fine-tuning on Together AI (5 Dec 2026)

Fine-tunes open LLMs on the 500 AlbNER training sentences and tests them on the 300 test sentences with the unchanged runner (`scripts/run_llm_ner.py`), parser and scorer.

## Setup

- Training data: `make_together_data.py` writes `data/finetune/train_zeroshot.jsonl` (500) and `dev_zeroshot.jsonl` (100). Each example is the zero-shot system prompt and user prompt from `run_llm_ner.py` (extracted from its source, so they are identical), with the gold spans as the assistant reply.
- Training: only LoRA, 3 epochs and 3 dev evaluations were set (`start_jobs.py`); everything else is Together's default, read back from the job records into `logs/finetune/hyperparams.json`. All three: LoRA r 64, alpha 128, learning rate 1e-5, cosine schedule, no warmup. The defaults differ by model: batch size 4 (Gemma), 2 (gpt-oss-120b), 1 (gpt-oss-20b); LoRA on all linear layers for Gemma, on the attention projections only for gpt-oss. The number of epochs was fixed in advance and checked on dev only (`logs/finetune/dev_loss.txt`). Dev loss fell over the 3 epochs for Gemma 4 31B (0.105, 0.052, 0.048) and gpt-oss-20b (0.206, 0.082, 0.080) but stayed flat for gpt-oss-120b (0.632, 0.677, 0.662), so the 120b probably did not converge at the default learning rate.
- Reasoning after fine-tuning: the training targets are bare JSON, and the fine-tuned gpt-oss models learned to skip reasoning (0 reasoning tokens on every test sentence at effort `low`, against about 100 to 160 completion tokens for the base models). Part of their drop may come from this, so the gpt-oss comparison is fine-tuned-without-reasoning against base-with-reasoning.
- Qwen 3.8 27B can be trained on Together but not served there, so it was dropped.
- Serving: each fine-tuned adapter is merged into its base model on a dedicated endpoint (2x H100 for Gemma and gpt-oss-120b, 1x H100 for gpt-oss-20b), on the same GPUs as the base control. For gpt-oss-20b the configuration is identical. For Gemma it is not: the base control is Together's FP8 build (`google-gemma-4-31B-it-FP8`), while the fine-tune is merged into the build Together fine-tunes on (precision not published), and the two apply slightly different chat templates (13 fewer prompt tokens per sentence on the fine-tuned endpoint). The gpt-oss-120b base ran serverless, precision not published. To remove the Gemma difference, the exact BF16 build the fine-tune was merged into was also run as a base, on the same configuration as the fine-tune (`*-tgbf16_*` files; identical prompt token counts). This matched base is the one to compare against.
- Base controls on Together, to separate fine-tuning from a change of provider: gpt-oss-120b serverless; Gemma 4 31B and gpt-oss-20b on dedicated endpoints (they are not serverless on Together).
- Reasoning: gpt-oss at `low`, as in the OpenRouter runs. Gemma with thinking off, which on Together has to be requested explicitly (`chat_template_kwargs: {enable_thinking: false}`); without it Gemma thinks invisibly and runs out of tokens.
- Test runs: 3 per configuration, zero-shot and few-shot (k=5 LaBSE retrieval), files tagged `*-ft_*` (fine-tuned) and `*-tgbase_*` (Together base) in `logs/round2/` and `predictions/round2/`. All 42 Together runs (36, plus 6 for the matched Gemma base added afterwards): no API errors, no JSON failures, no truncations. Results were checked independently (recomputed F1 with seqeval, bootstrap reimplemented; every verdict stable over 100 seeds).
- Significance: `scripts/bootstrap_finetune.py`, same method as `bootstrap_round2.py`. Output in `logs/round2/bootstrap_finetune.txt`.

## Results (mean micro F1 of 3 runs)

| Model | Setting | Zero-shot | Few-shot |
|---|---|---|---|
| Gemma 4 31B | OpenRouter base | 0.752 | 0.833 |
| | Together base (FP8 build) | 0.758 | 0.828 |
| | Together base (matched BF16 build) | 0.749 | 0.825 |
| | Together fine-tuned | 0.774 | 0.841 |
| gpt-oss-120b | OpenRouter base | 0.704 | 0.744 |
| | Together base | 0.710 | 0.735 |
| | Together fine-tuned | 0.669 | 0.712 |
| gpt-oss-20b | OpenRouter base | 0.631 | 0.697 |
| | Together base | 0.627 | 0.694 |
| | Together fine-tuned | 0.623 | 0.657 |

Bootstrap, fine-tuned against Together base:

- Gemma against its matched BF16 base: +0.025 zero-shot and +0.016 few-shot, both significant (7/9 and 9/9 run pairs). Against the FP8 base: +0.016 (not significant) and +0.013 (significant, 6/9). BF16 against FP8 base is not significant.
- gpt-oss-120b zero-shot −0.040 and gpt-oss-20b few-shot −0.038 are significantly worse; the other two differences are not significant.
- For every model, the fine-tuned model without examples is significantly worse than the base model with 5 retrieved examples, by 0.055 to 0.071 (9/9 pairs each).
- Together and OpenRouter base runs never differ significantly.
- Fine-tuned Gemma few-shot (0.841) is level with Mistral Large 4 few-shot (0.840).

## Scripts

| Script | Purpose |
|---|---|
| `together_client.py` | Together client; reads the key from the environment or `../../../.env`, never prints it |
| `make_together_data.py` | Builds the training and dev files |
| `check_hardware.py`, `start_jobs.py`, `check_jobs.py`, `job_events.py`, `job_objects.py` | Start and monitor the training jobs (`logs/finetune/jobs.json`) |
| `save_hyperparams.py` | Reads back the hyperparameters Together used into `logs/finetune/hyperparams.json` |
| `tg.py`, `dedicated_models.py`, `show_configs.py` | Run the Together CLI with the key; list deployable models and their GPU configs |
| `ep2.py`, `run_endpoint.py` | Dedicated endpoints (Together's v2 API): wait, run the test set, delete. Endpoints bill per minute, so `run_endpoint.py` always deletes in the end |
| `think_test.py`, `compare_raw.py` | Diagnostics: the Gemma thinking check, and raw-output comparison between two runs |

Cost: $14 of training (Gemma $4, gpt-oss-20b $4, gpt-oss-120b $6) and about $4 of endpoint time.
