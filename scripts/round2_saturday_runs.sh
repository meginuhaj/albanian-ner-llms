#!/bin/bash
# Round 2, step 2: the RQ3 and RQ5 runs, all few-shot on the test set.
#   - rerun of gpt-oss 20B zero-shot r1 (2 requests failed on rate limits; the
#     incomplete run is kept in logs/round2/incomplete/)
#   - RQ3: gpt-oss 120B at reasoning high, pinned deepinfra/bf16, 3 runs
#   - RQ5 precision: gpt-oss 120B at reasoning low on four more backends, 3 runs each
#     (deepinfra/bf16 already ran in step 1)
#   - RQ5 unpinned: gpt-oss 120B, Gemma 4 31B, DeepSeek V4 Pro, 3 runs each
# One background job per backend, so no backend gets more than one run at a time;
# 3 workers per run to stay under rate limits. Run from inside scripts/.
PY=${PY:-python3}
OUT=../logs/round2/test_stdout
mkdir -p $OUT
one () {  # model name mode pin reasoning run
  "$PY" run_llm_ner.py --model "$1" --name "$2" --mode "$3" --split test --pin "$4" \
    --reasoning "$5" --run "$6" --workers 3 > "$OUT/$2_$3_$5_${4//\//-}_r$6.txt" 2>&1
}
three () { for r in 1 2 3; do one "$@" $r; done; }

G120=openai/gpt-oss-120b
{ one openai/gpt-oss-20b gptoss20b zeroshot deepinfra/bf16 low 1
  three $G120 gptoss120b fewshot deepinfra/bf16 high; } &
three $G120 gptoss120b fewshot cerebras/fp16  low &
three $G120 gptoss120b fewshot coreweave/fp4  low &
three $G120 gptoss120b fewshot nebius/fp4     low &
three $G120 gptoss120b fewshot venice/int4    low &
three $G120                         gptoss120b    fewshot none low &
three google/gemma-4-31b-it         gemma4-31b    fewshot none off &
three deepseek/deepseek-v4-pro-0813 deepseekv4pro fewshot none off &
wait
echo ALL_DONE
