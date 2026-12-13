"""qwen4 35B-A3B в STRATA (пресет q4-iq4xs) рядом с 4-битным судьёй clef-q4 в Ollama.

Сначала поднимается STRATA (в работе она держится постоянно), потом в оставшуюся видеопамять
грузится судья с N слоями на GPU (clef-q4-g0/g8/g16/g99). Для каждого N: видеопамять по nvidia-smi
и по /api/ps, время ответа судьи на 4 задачах, скорость qwen4 до и после загрузки судьи
(та же проба, что bench/speed_probe.py: 512 токенов, медиана 3). Падение скорости qwen4 —
признак, что драйвер вытеснил часть памяти в ОЗУ.
Журнал и итог: logs/inspect/strata-coexist.txt и .json.
Запуск: .venv\\Scripts\\python.exe bench\\strata_coexist.py [слои судьи ...]
"""
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pipeline as P                                       # noqa: E402
import strata_ctl as R                                     # noqa: E402
import speed_probe as S                                    # noqa: E402
from router import policy                                  # noqa: E402

LOG = P.LOGS / "strata-coexist.txt"
OUT = P.LOGS / "strata-coexist.json"
MODEL = "qwen4-35b-a3b-ud-iq4_xs"
TASKS = ("Переведи на английский: привет", "Почини падающий тест в CI",
         "Спроектируй архитектуру сервиса", "Сравни тарифы связи")


def say(text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


R.say = say  # журнал запуска/остановки STRATA — в журнал этого замера


def strata_speed():
    runs = [S.one(R.BASE, MODEL) for _ in range(3)]
    return {"decode_tps_median": statistics.median(r["decode_tps"] for r in runs),
            "runs": [r["decode_tps"] for r in runs], "ttft_s": [r["ttft_s"] for r in runs]}


def judge_unload():
    ps = json.load(urllib.request.urlopen(P.OLLAMA + "/api/ps", timeout=10))
    for m in ps.get("models", []):
        P.post("/api/generate", {"model": m["name"], "keep_alive": 0}, timeout=120)


def main(gs):
    rows = {"started": time.strftime("%Y-%m-%d %H:%M"), "vram_idle_mib": P.vram_mib(), "configs": []}
    judge_unload()
    started = False
    if not R.up():
        R.start()
        started = True
    try:
        S.one(R.BASE, MODEL)                        # прогрев
        rows["vram_strata_mib"] = P.vram_mib()
        rows["strata_alone"] = strata_speed()
        say(f"STRATA одна: {rows['vram_strata_mib']} МиБ, {rows['strata_alone']}")
        for g in gs:
            row = {"judge_gpu_layers": g}
            try:
                lat = [P.post("/v1/systemone", policy.build_request(t, f"clef-q4-g{g}"), timeout=300)[1]
                       for t in TASKS]
                row["judge_s"] = [round(x, 2) for x in lat]
                ps = json.load(urllib.request.urlopen(P.OLLAMA + "/api/ps", timeout=10))
                row["judge_vram_mib"] = {m["name"]: round(m.get("size_vram", 0) / 2**20) for m in ps["models"]}
                row["judge_size_mib"] = {m["name"]: round(m.get("size", 0) / 2**20) for m in ps["models"]}
                row["vram_total_mib"] = P.vram_mib()
                row["strata_with_judge"] = strata_speed()
                row["judge_s_after"] = [round(P.post("/v1/systemone", policy.build_request(t, f"clef-q4-g{g}"),
                                                     timeout=300)[1], 2) for t in TASKS]
            except Exception as e:
                row["error"] = repr(e)[:300]
            say(f"судья g{g}: {row}")
            rows["configs"].append(row)
            OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            judge_unload()
        rows["strata_after_all"] = strata_speed()
        say(f"STRATA после всех: {rows['strata_after_all']}")
    finally:
        judge_unload()
        if started:
            R.stop()
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        say("готово")


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [0, 8, 16, 99])
