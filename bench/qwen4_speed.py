"""Скорость qwen4 в Ollama: влияние GGML_CUDA_NO_PINNED и числа слоёв экспертов в ОЗУ (LLAMA_ARG_N_CPU_MOE).

Зачем: чужой замер на той же 4090 — 127.6 ток/с без MTP (llama.cpp b12973), у нас 67 ток/с.
Каждая точка — 3 замера по 300 токенов (think=False), берётся медиана. В конце — исходные настройки Ollama.
Журнал: logs/inspect/qwen4-speed.txt, итог: logs/inspect/qwen4-speed.json.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

P.JOURNAL = P.LOGS / "qwen4-speed.txt"
MODEL = "qwen4-moe"
POINTS = [("1", 10), (None, 10), (None, 8), (None, 6)]   # первая точка — прежняя раскладка для сверки


def main():
    rows = []
    for pinned, n in POINTS:
        P.set_ollama({"OLLAMA_MAX_LOADED_MODELS": "1", "LLAMA_ARG_N_CPU_MOE": str(n), "GGML_CUDA_NO_PINNED": pinned})
        try:
            speeds = [P.gen_speed(MODEL) for _ in range(3)]
            row = {"no_pinned": pinned, "n_cpu_moe": n, "tok_s": statistics.median(speeds), "all": speeds,
                   "vram_mib": P.vram_mib()}
        except Exception as e:
            row = {"no_pinned": pinned, "n_cpu_moe": n, "error": repr(e)[:200]}
        P.say(f"  {row}")
        rows.append(row)
        (P.LOGS / "qwen4-speed.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    P.restore_ollama()
    P.say("готово")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        P.say(f"СБОЙ: {e!r}")
        P.restore_ollama()
