#!/bin/bash
# Resume: the 14 runs cut off at 15:05 on
# 4 December when the Claude Code session that started them ended. Same settings as
# round2_test_runs.sh and round2_saturday_runs.sh; finished runs are not repeated.
# One background job per backend. Run from inside scripts/.
PY=${PY:-python3}
OUT=../logs/round2/test_stdout
mkdir -p $OUT
one () {  # model name mode pin reasoning run workers
  "$PY" run_llm_ner.py --model "$1" --name "$2" --mode "$3" --split test --pin "$4" \
    --reasoning "$5" --run "$6" --workers "$7" > "$OUT/$2_$3_$5_${4//\//-}_r$6.txt" 2>&1
}
G120=openai/gpt-oss-120b
M=mistralai/mistral-large-4-0
# Mistral: 5 workers, as in step 1
{ one $M mistrallarge4 zeroshot mistral/zdr low 2 5; one $M mistrallarge4 zeroshot mistral/zdr low 3 5
  for r in 1 2 3; do one $M mistrallarge4 fewshot mistral/zdr low $r 5; done; } &
{ for r in 1 2 3; do one $G120 gptoss120b fewshot deepinfra/bf16 high $r 3; done; } &
one $G120 gptoss120b fewshot cerebras/fp16 low 3 3 &
{ one $G120 gptoss120b fewshot coreweave/fp4 low 2 3; one $G120 gptoss120b fewshot coreweave/fp4 low 3 3; } &
{ one $G120 gptoss120b fewshot venice/int4 low 2 3; one $G120 gptoss120b fewshot venice/int4 low 3 3; } &
one deepseek/deepseek-v4-pro-0813 deepseekv4pro fewshot none off 3 3 &
wait
echo ALL_DONE
