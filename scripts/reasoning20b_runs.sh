#!/bin/bash
# gpt-oss-20b few-shot at high reasoning, pinned deepinfra/bf16, 3 runs (6 Dec): a second
# model for the Reasoning paragraph (Section 4.1), same settings as the gpt-oss-120b high
# runs in round2_resume_runs.sh. Run from inside scripts/.
PY=${PY:-python3}
OUT=../logs/round2/test_stdout
mkdir -p $OUT
for r in 1 2 3; do
  "$PY" run_llm_ner.py --model openai/gpt-oss-20b --name gptoss20b --mode fewshot --split test \
    --pin deepinfra/bf16 --reasoning high --run $r --workers 3 \
    > "$OUT/gptoss20b_fewshot_high_deepinfra-bf16_r$r.txt" 2>&1 &
done
wait
echo ALL_DONE
