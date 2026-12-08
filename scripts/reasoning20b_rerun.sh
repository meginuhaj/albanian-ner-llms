#!/bin/bash
# Rerun of gpt-oss-20b few-shot high-reasoning runs 1-3 (6 Dec). The first attempt ran all
# three in parallel and each lost 2-3 requests to 429 upstream rate limits, so all three
# were incomplete; those files are kept in logs/round2/incomplete/. The reruns go one
# after another to stay under the rate limit. Run from inside scripts/.
PY=${PY:-python3}
OUT=../logs/round2/test_stdout
for r in 1 2 3; do
  "$PY" run_llm_ner.py --model openai/gpt-oss-20b --name gptoss20b --mode fewshot --split test \
    --pin deepinfra/bf16 --reasoning high --run $r --workers 3 \
    > "$OUT/gptoss20b_fewshot_high_deepinfra-bf16_r$r.txt" 2>&1
  echo "run $r done: $(grep -c INCOMPLETE $OUT/gptoss20b_fewshot_high_deepinfra-bf16_r$r.txt) incomplete flag(s)"
done
echo RERUNS_DONE
