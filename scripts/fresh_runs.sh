#!/bin/bash
# Fresh test set (Step 3): the 100 post-October-2026 Wikipedia sentences
# labelled by Megi (data/fresh.txt, from data/contamination/fresh_annotated.tsv). The six
# new models at their main pinned settings, zero-shot and few-shot (examples retrieved
# from AlbNER train), one run each. About $1.30. Run from inside scripts/: bash fresh_runs.sh
PY=${PY:-python3}
mkdir -p ../logs/round2/fresh_stdout
run_model () {  # model name pin reasoning
  for mode in zeroshot fewshot; do
    "$PY" run_llm_ner.py --model "$1" --name "$2" --mode $mode --split fresh \
      --pin "$3" --reasoning "$4" --run 1 > "../logs/round2/fresh_stdout/$2_${mode}.txt" 2>&1
  done
}
run_model openai/gpt-oss-20b            gptoss20b     deepinfra/bf16 low &
run_model openai/gpt-oss-120b           gptoss120b    deepinfra/bf16 low &
run_model google/gemma-4-31b-it         gemma4-31b    deepinfra/fp8  off &
run_model qwen/qwen3.8-27b              qwen38-27b    deepinfra/fp8  off &
run_model deepseek/deepseek-v4-pro-0813 deepseekv4pro deepinfra/fp8  off &
run_model mistralai/mistral-large-4-0   mistrallarge4 mistral/zdr    low &
wait
echo ALL_DONE
