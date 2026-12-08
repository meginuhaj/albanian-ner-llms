#!/bin/bash
# Pinned reruns of the earlier models (RQ1): the earlier study ran four
# of its five models unpinned, once. Rerun here with run_llm_ner.py (same prompts as
# the new models), pinned to deepinfra/fp8, 3 runs each, zero-shot and few-shot.
# Qwen 2.5 7B and Hermes 3 405B are no longer served on OpenRouter (checked 5 Dec 2026)
# and cannot be rerun; their earlier single unpinned runs are reported with that caveat.
# Run from inside scripts/.
PY=${PY:-python3}
OUT=../logs/round2/test_stdout
mkdir -p $OUT
run_model () {  # model name
  for mode in zeroshot fewshot; do
    for r in 1 2 3; do
      "$PY" run_llm_ner.py --model "$1" --name "$2" --mode $mode --split test \
        --pin deepinfra/fp8 --reasoning none --run $r --workers 3 > "$OUT/$2_${mode}_none_deepinfra-fp8_r$r.txt" 2>&1
    done
  done
}
run_model meta-llama/llama-3.1-8b-instruct         llama31-8b &
run_model mistralai/mistral-small-3.2-24b-instruct mistralsmall32 &
run_model qwen/qwen-2.5-72b-instruct               qwen25-72b &
wait
echo ALL_DONE
