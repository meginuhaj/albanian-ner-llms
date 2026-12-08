#!/bin/bash
# Round 2, step 1: full test-set runs for the six new models,
# zero-shot and few-shot, 3 pinned runs each, at each model's main setting.
# One background job per model; runs within a model go one after another.
# Run from inside scripts/:  bash round2_test_runs.sh
PY=${PY:-python3}
mkdir -p ../logs/round2/test_stdout
run_model () {  # model name pin reasoning
  for mode in zeroshot fewshot; do
    for r in 1 2 3; do
      "$PY" run_llm_ner.py --model "$1" --name "$2" --mode $mode --split test \
        --pin "$3" --reasoning "$4" --run $r > "../logs/round2/test_stdout/$2_${mode}_r$r.txt" 2>&1
    done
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
