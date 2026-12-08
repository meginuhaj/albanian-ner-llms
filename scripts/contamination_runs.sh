#!/bin/bash
# Contamination probe (RQ5) for the six new models, at each model's
# main pinned endpoint and reasoning setting (as in round2_test_runs.sh).
# 800 requests per model: 400 sentences (300 AlbNER test + 100 control) x 2 prompts.
# One background job per model. Run from inside scripts/:  bash contamination_runs.sh
PY=${PY:-python3}
OUT=../logs/contamination/stdout
mkdir -p $OUT
probe () {  # model name pin reasoning workers
  "$PY" run_contamination_probe.py --model "$1" --name "$2" --pin "$3" --reasoning "$4" \
    --workers "$5" > "$OUT/$2.txt" 2>&1
}
probe openai/gpt-oss-20b            gptoss20b     deepinfra/bf16 low 3 &
probe openai/gpt-oss-120b           gptoss120b    deepinfra/bf16 low 3 &
probe google/gemma-4-31b-it         gemma4-31b    deepinfra/fp8  off 3 &
probe qwen/qwen3.8-27b              qwen38-27b    deepinfra/fp8  off 3 &
probe deepseek/deepseek-v4-pro-0813 deepseekv4pro deepinfra/fp8  off 3 &
probe mistralai/mistral-large-4-0   mistrallarge4 mistral/zdr    low 5 &
wait
echo ALL_DONE
