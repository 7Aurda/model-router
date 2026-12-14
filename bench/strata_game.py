"""Замер «игрового режима»: судья выгружен, STRATA с маленьким кэшем экспертов в видеопамяти (--set expert-cache=N),
чтобы игре осталась почти вся карта, а Гермес продолжал работать на qwen4.

  .venv\\Scripts\\python.exe bench\\strata_game.py [N ...]       по умолчанию 0 1024 2048

Для каждого N: STRATA перезапускается (контекст 65 536, картинки на процессоре — как у связки), меряются видеопамять
(всего на карте и прирост от STRATA), скорость текста, холодное чтение запроса ~16 тыс. токенов (системный промпт
Гермеса — такого порядка) и картинка. Настройки запуска пресета переписываются: копию делает тот, кто запускает,
и сам возвращает обычную связку после замера. Итог — logs/inspect/strata-game.json.
"""
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P                                       # noqa: E402
import strata_ctl as C                                     # noqa: E402
import strata_long as L                                    # noqa: E402
import strata_reserve as R                                 # noqa: E402
import strata_vision as V                                  # noqa: E402

CONTEXT = 65536
OUT = P.LOGS / "strata-game.json"


def launch(n):
    R.subprocess.run([C.CMD, "launch", "--preset", C.PRESET, "--vision", "cpu", "--set", f"expert-cache={n}",
                      "--set", f"max-context={CONTEXT}", "--yes", "--no-tui"], check=True, capture_output=True,
                     timeout=900)
    t = time.time()
    while not C.up():
        if time.time() - t > 900:
            raise SystemExit("STRATA не поднялась за 15 минут")
        time.sleep(5)


def main(sizes):
    res = {"started": time.strftime("%Y-%m-%d %H:%M"), "context": CONTEXT, "runs": []}
    R.judge_unload()
    if C.up():
        C.stop()
    time.sleep(8)
    res["vram_empty_mib"] = P.vram_mib()
    R.say(f"карта без судьи и STRATA: {res['vram_empty_mib']} МиБ")
    try:
        for n in sizes:
            start = R.log_size()
            R.say(f"  STRATA: expert-cache={n}")
            launch(n)
            run = {"expert_cache": n, "vram_mib": P.vram_mib()}
            run["strata_mib"] = run["vram_mib"] - res["vram_empty_mib"]
            speeds = []
            for _ in range(3):
                r, s = V.chat("Напиши 400 слов о синтезаторах.", 1500)
                speeds.append(round(r["usage"]["completion_tokens"] / s, 1))
            run["text_tps"] = speeds
            run["long_16k"] = L.one_long(L.build_prompt(16000, f"game-{n}-{time.time():.0f}"))
            run["image"] = V.image_case(V.small_image)["runs"][0]
            run["vram_after_mib"] = P.vram_mib()
            text = R.log_tail_from(start)
            run["engine_restarts"] = text.count("stopped unexpectedly")
            run["cache_log"] = R.re.findall(r"filling the GPU's expert cache \((\d+) experts, ([\d.]+) GiB", text)
            R.say(f"  итог N={n}: STRATA {run['strata_mib']} МиБ, текст {speeds} ток/с, "
                  f"16k холодно {run['long_16k'].get('ttft_s')} с, генерация {run['long_16k'].get('decode_tps')}, "
                  f"картинка {run['image']['s']} с")
            res["runs"].append(run)
            OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            C.stop()
            time.sleep(8)
    finally:
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        R.say("готово (STRATA остановлена, судья выгружен — связку поднимает тот, кто запускал)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main([int(a) for a in sys.argv[1:]] or [0, 1024, 2048])
