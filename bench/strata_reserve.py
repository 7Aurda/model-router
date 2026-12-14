"""qwen4 в STRATA рядом с судьёй clef-q4, когда STRATA оставляет под судью видеопамять (--vram-reserve-mib).

Зачем: в живом прогоне 14.12 STRATA с запасом 512 МиБ заняла кэшем экспертов 16,25 ГиБ; судья g99 ушёл в подкачку
драйвера, STRATA через 2 минуты зависла («нет прогресса 60 с»), перезапустилась с кэшем 13,25 ГиБ и дальше шла
на 50–60 ток/с вместо 221. Здесь судья грузится ПЕРВЫМ, STRATA стартует с запасом под него — подкачки быть не должно.

Для каждой раскладки (запас МиБ, слои судьи на GPU, параллельных запросов):
- размер кэша экспертов и попадания — из журнала STRATA;
- скорость одной задачи (512 токенов, медиана 3) и двух одновременных;
- время судьи; чередование «судья → ответ qwen4» 10 раз подряд, как в работе маршрутизатора;
- перезапуски движка за время раскладки (строки «stopped unexpectedly» в журнале).
Итог: logs/inspect/strata-reserve.json, журнал logs/inspect/strata-reserve.txt.
Запуск: .venv\\Scripts\\python.exe bench\\strata_reserve.py
"""
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pipeline as P                                       # noqa: E402
import speed_probe as S                                    # noqa: E402
import strata_ctl as C                                     # noqa: E402
from router import policy                                  # noqa: E402

LOG = P.LOGS / "strata-reserve.txt"
OUT = P.LOGS / "strata-reserve.json"
SERVER_LOG = Path.home() / "AppData" / "Local" / "Strata" / "runtime" / f"launch-{C.PRESET}.server.log"
MODEL = "qwen4-35b-a3b-ud-iq4_xs"
TASKS = ("Переведи на английский: привет", "Почини падающий тест в CI",
         "Спроектируй архитектуру сервиса", "Сравни тарифы связи")
# (запас МиБ, слои судьи на GPU, параллельных запросов в STRATA)
LAYOUTS = [(9500, 99, 1), (9500, 99, 2), (6500, 16, 1)]


def say(text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


C.say = say


def log_tail_from(offset):
    try:
        with open(SERVER_LOG, "rb") as f:
            f.seek(offset)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def log_size():
    try:
        return SERVER_LOG.stat().st_size
    except OSError:
        return 0


def judge(g):
    return round(P.post("/v1/systemone", policy.build_request(TASKS[0], f"clef-q4-g{g}"), timeout=300)[1], 2)


def judge_unload():
    ps = json.load(urllib.request.urlopen(P.OLLAMA + "/api/ps", timeout=10))
    for m in ps.get("models", []):
        P.post("/api/generate", {"model": m["name"], "keep_alive": 0}, timeout=120)


def strata_launch(reserve, parallel, extra=()):
    say(f"  STRATA: запуск, запас {reserve} МиБ, параллельно {parallel} {' '.join(extra)}")
    sets = [a for s in extra for a in ("--set", s)]
    subprocess.run([C.CMD, "launch", "--preset", C.PRESET, "--set", f"vram-reserve-mib={reserve}", *sets,
                    "--parallel", str(parallel), "--yes", "--no-tui"], check=True, capture_output=True, timeout=900)
    for _ in range(180):
        if C.up():
            return
        time.sleep(5)
    raise SystemExit("STRATA не поднялась за 15 минут")


def two_at_once():
    out = [None, None]

    def run(i):
        t = time.time()
        try:
            r = S.one(C.BASE, MODEL)
            out[i] = {"decode_tps": r["decode_tps"], "wall_s": round(time.time() - t, 1)}
        except Exception as e:
            out[i] = {"error": repr(e)[:200]}
    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    t = time.time()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return {"each": out, "wall_s": round(time.time() - t, 1)}


def one_layout(reserve, g, parallel):
    row = {"reserve_mib": reserve, "judge_gpu_layers": g, "parallel": parallel}
    judge_unload()
    if C.up():
        C.stop()
    row["judge_first_s"] = judge(g)                        # судья занимает память раньше STRATA
    ps = json.load(urllib.request.urlopen(P.OLLAMA + "/api/ps", timeout=10))
    row["judge_vram_mib"] = {m["name"]: round(m.get("size_vram", 0) / 2**20) for m in ps["models"]}
    start = log_size()
    strata_launch(reserve, parallel)
    S.one(C.BASE, MODEL)                                   # прогрев
    row["vram_total_mib"] = P.vram_mib()
    runs = [S.one(C.BASE, MODEL) for _ in range(3)]
    row["single_tps"] = statistics.median(r["decode_tps"] for r in runs)
    row["single_runs"] = [r["decode_tps"] for r in runs]
    row["two_at_once"] = two_at_once()
    cycles = []
    for i in range(10):                                    # как маршрутизатор: судья, затем ответ
        t = time.time()
        j = judge(g)
        r = S.one(C.BASE, MODEL)
        cycles.append({"judge_s": j, "ttft_s": r["ttft_s"], "decode_tps": r["decode_tps"],
                       "cycle_s": round(time.time() - t, 1)})
    row["cycles"] = cycles
    row["cycle_judge_s_median"] = statistics.median(c["judge_s"] for c in cycles)
    row["cycle_tps_median"] = statistics.median(c["decode_tps"] for c in cycles)
    row["vram_after_mib"] = P.vram_mib()
    text = log_tail_from(start)
    cache = re.findall(r"filling the GPU's expert cache \((\d+) experts, ([\d.]+) GiB", text)
    row["expert_cache"] = [{"experts": int(n), "gib": float(g_)} for n, g_ in cache]
    hits = [float(x) for x in re.findall(r"expert cache ([\d.]+)% hit", text)]
    row["expert_hit_median"] = statistics.median(hits) if hits else None
    row["engine_restarts"] = text.count("stopped unexpectedly")
    return row


def main():
    rows = {"started": time.strftime("%Y-%m-%d %H:%M"), "vram_idle_mib": P.vram_mib(), "layouts": []}
    try:
        for reserve, g, parallel in LAYOUTS:
            try:
                row = one_layout(reserve, g, parallel)
            except Exception as e:
                row = {"reserve_mib": reserve, "judge_gpu_layers": g, "parallel": parallel, "error": repr(e)[:300]}
            say(f"раскладка {reserve}/{g}/{parallel}: " + json.dumps(
                {k: v for k, v in row.items() if k not in ("cycles", "single_runs")}, ensure_ascii=False))
            rows["layouts"].append(row)
            OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        judge_unload()
        if C.up():
            C.stop()
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        say("готово")


if __name__ == "__main__":
    main()
