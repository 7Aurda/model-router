#!/usr/bin/env bash
# Соревнование локальных моделей. Аргументы: LIMIT LOGDIR модель...
# Одинаковые задачи у всех моделей: --sample-shuffle 42 + --limit.
LIMIT=$1; LOGDIR=$2; shift 2
export PYTHONIOENCODING=utf-8 OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
TASKS=(
  "inspect_evals/humaneval"
  "inspect_evals/bigcodebench"
  "inspect_evals/bfcl -T categories=[live_simple,live_multiple,live_parallel,live_parallel_multiple,live_irrelevance,live_relevance,multi_turn_base]"
  "inspect_evals/ifeval"
  "inspect_evals/mmlu_pro"
  "inspect_evals/gpqa_diamond"
  "inspect_evals/mgsm -T languages=[ru]"
  "inspect_evals/drop"
)
for m in "$@"; do
  for t in "${TASKS[@]}"; do
    start=$(date +%s)
    .venv/Scripts/inspect eval $t --model ollama/$m --limit $LIMIT --sample-shuffle 42 \
      --max-connections 1 --epochs 1 --max-tokens 16384 --time-limit 900 --fail-on-error 0.2 \
      --log-dir $LOGDIR --display plain > $LOGDIR/last.txt 2>&1
    res=$(grep -E "^(accuracy|mean|final_acc|overall)" $LOGDIR/last.txt | head -2 | tr -s ' ' | tr '\n' ';')
    err=$(grep -m1 -E "^(Traceback|[A-Za-z]*Error)|Task interrupted|failed" $LOGDIR/last.txt | cut -c1-150)
    echo "$(date +%H:%M) | $m | $t | $(( $(date +%s) - start )) s | $res ${err:+ERR: $err}"
  done
done
