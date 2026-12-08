#!/bin/bash
# Pool-size test (Alex's email 5 Dec): few-shot with the five examples
# retrieved from only 25, 50 or 100 training sentences instead of all 500. Three random
# subsets per size (pool seeds 1-3), one run each, Gemma 4 and Qwen3.8 at their main
# pinned settings. About $1.20 in total. Run from inside scripts/: bash pool_size_runs.sh
PY=${PY:-python3}
mkdir -p ../logs/round2/pool_stdout
run_model () {  # model name pin reasoning
  for n in 25 50 100; do
    for s in 1 2 3; do
      "$PY" run_llm_ner.py --model "$1" --name "$2" --mode fewshot --split test --pin "$3" \
        --reasoning "$4" --run 1 --pool $n --pool-seed $s > "../logs/round2/pool_stdout/$2_pool${n}s$s.txt" 2>&1
    done
  done
}
run_model google/gemma-4-31b-it gemma4-31b deepinfra/fp8 off &
run_model qwen/qwen3.8-27b      qwen38-27b deepinfra/fp8 off &
wait
echo ALL_DONE
