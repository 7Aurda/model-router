#!/usr/bin/env bash
# Пилот: по 5 задач из двух наборов на каждой модели, чтобы оценить время полного прогона.
export PYTHONIOENCODING=utf-8 OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
for m in gemma4:26b gemma4:26b-a4b-it-qat qwen3.8:27b; do
  for t in "inspect_evals/mgsm -T languages=[ru]" "inspect_evals/ifeval"; do
    start=$(date +%s)
    .venv/Scripts/inspect eval $t --model ollama/$m --limit 5 --log-dir logs/inspect/pilot --display plain --max-connections 1 2>&1 | grep -E "^accuracy|final_acc|Error" | head -3
    echo "$m | $t | $(( $(date +%s) - start )) s"
  done
done
