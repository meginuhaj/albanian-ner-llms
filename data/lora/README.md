# Files for the LoRA runs

Written by `scripts/lora_io.py export` from the same prompt code as the prompted runs
(`scripts/run_llm_ner.py`), so the fine-tuned models see the same prompts and answer format.

| File | Lines | Use |
|---|---|---|
| `train.jsonl` | 500 | fine-tuning data: `{"messages": [system, user, assistant]}`, the zero-shot prompt with the gold spans as the answer |
| `dev.jsonl` | 100 | validation (development loss) |
| `test_zeroshot.jsonl` | 300 | test prompts, zero-shot, with `"idx"` (0 to 299) |
| `test_fewshot.jsonl` | 300 | test prompts with the five retrieved examples used in every main run, with `"idx"` |

The answer format is a JSON array of spans, `[{"start": 3, "end": 4, "type": "PER"}]`, with
inclusive token indices, as in the system prompt. Raw answers are parsed and scored with the
same code as the main runs:

    python lora_io.py score --input <file>.jsonl --name gemma4-31b-lora --mode zeroshot --seed 1
