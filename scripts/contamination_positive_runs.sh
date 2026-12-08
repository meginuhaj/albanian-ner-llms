#!/bin/bash
# Positive control for the contamination probe (RQ5): the six new models
# on 58 sentences of the Albanian UDHR (116 requests each: general and guided prompts),
# same endpoints and settings as contamination_runs.sh. Run from inside scripts/.
PY=${PY:-python3}
OUT=../logs/contamination/stdout
mkdir -p $OUT
probe () {  # model name pin reasoning workers
  "$PY" run_contamination_probe.py --model "$1" --name "$2" --pin "$3" --reasoning "$4" \
    --workers "$5" --sources positive > "$OUT/$2_positive.txt" 2>&1
}
probe openai/gpt-oss-20b            gptoss20b     deepinfra/bf16 low 3 &
probe openai/gpt-oss-120b           gptoss120b    deepinfra/bf16 low 3 &
probe google/gemma-4-31b-it         gemma4-31b    deepinfra/fp8  off 3 &
probe qwen/qwen3.8-27b              qwen38-27b    deepinfra/fp8  off 3 &
probe deepseek/deepseek-v4-pro-0813 deepseekv4pro deepinfra/fp8  off 3 &
probe mistralai/mistral-large-4-0   mistrallarge4 mistral/zdr    low 2 &
wait
echo ALL_DONE
