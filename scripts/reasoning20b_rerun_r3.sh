#!/bin/bash
# Second redo of gpt-oss-20b few-shot high-reasoning run 3 (7 Dec): the redo of 6 Dec lost
# 2 requests to 429 upstream rate limits (copy in logs/round2/incomplete/, *_r3_rerun_incomplete*).
# Same model, endpoint and settings; 2 workers instead of 3 to stay further under the rate
# limit (concurrency does not change any request or its answer). Run from inside scripts/.
PY=${PY:-python3}
OUT=../logs/round2/test_stdout
"$PY" run_llm_ner.py --model openai/gpt-oss-20b --name gptoss20b --mode fewshot --split test \
  --pin deepinfra/bf16 --reasoning high --run 3 --workers 2 \
  > "$OUT/gptoss20b_fewshot_high_deepinfra-bf16_r3.txt" 2>&1
echo "run 3 done: $(grep -c INCOMPLETE $OUT/gptoss20b_fewshot_high_deepinfra-bf16_r3.txt) incomplete flag(s)"
