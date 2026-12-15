"""qwen4 в STRATA рядом с судьёй clef-q4-g99 на длинных запросах, как из OpenCode (8–24 тысячи токенов входа).

Короткий запрос из strata_reserve.py не нагружает кэш токенов и чтение входа. Здесь вход собирается из файлов
самого репозитория (код и документы, они публичные), у каждого размера уникальное начало, чтобы первый
запрос читался целиком; повторы того же запроса показывают работу кэша префикса — так OpenCode шлёт ход за ходом.

Порядок как в будущем автозапуске: судья грузится первым, затем STRATA с запасом --set vram-reserve-mib=N.
На каждый размер: 3 цикла «судья → длинный запрос» (первый холодный, два тёплых). Пишется время до первого
токена (чтение входа), скорость генерации, число токенов входа, видеопамять, перезапуски движка.
Итог: logs/inspect/strata-long.json. Запуск: .venv\\Scripts\\python.exe bench\\strata_long.py <запас МиБ> [слои судьи, 99]
"""
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pipeline as P                                       # noqa: E402
import speed_probe as S                                    # noqa: E402
import strata_ctl as C                                     # noqa: E402
import strata_reserve as R                                 # noqa: E402

OUT = P.LOGS / "strata-long.json"
SOURCES = ["router/server.py", "README.md", "router/policy.py", "docs/PLAN.md", "router/claude_bridge.py",
           "tests/test_server.py", "bench/pipeline.py"]
SIZES = [8000, 16000, 24000]                               # целевые токены входа (контекст STRATA — 32768)
CHARS_PER_TOKEN = 3.2                                      # догадка для смеси кода и русского текста; факт — usage


def build_prompt(tokens, tag):
    root = HERE.parent
    text = "".join(f"\n\n=== {p} ===\n" + (root / p).read_text(encoding="utf-8") for p in SOURCES)
    need = int(tokens * CHARS_PER_TOKEN)
    text = text * (need // len(text) + 1)                  # файлов хватает на ~32 тыс. токенов: дальше повтор
    body = text[:need]
    return (f"[сессия {tag}] Ниже файлы проекта model-router.\n{body}\n\n"
            "Вопрос: где в этом коде решается, на какую ступень отправить задачу? Ответь кратко, со ссылками на функции.")


def one_long(prompt):
    S.PROMPT = prompt
    body_usage = {}
    orig = S.json.loads

    def spy(s, *a, **k):                                   # usage.prompt_tokens из потока
        j = orig(s, *a, **k)
        if isinstance(j, dict) and j.get("usage"):
            body_usage.update(j["usage"])
        return j
    S.json.loads = spy
    try:
        r = S.one(C.BASE, R.MODEL)
    finally:
        S.json.loads = orig
    r["prompt_tokens"] = body_usage.get("prompt_tokens")
    return r


G = [99]
CTX = [None]                                               # третий аргумент: --set max-context=N


def main(reserve):
    R.LOG = P.LOGS / "strata-long.txt"
    res = {"started": time.strftime("%Y-%m-%d %H:%M"), "reserve_mib": reserve, "judge": f"clef-q4-g{G[0]}", "max_context": CTX[0] or 32768, "sizes": []}
    try:
        R.judge_unload()
        if C.up():
            C.stop()
        res["judge_first_s"] = R.judge(G[0])
        start = R.log_size()
        R.strata_launch(reserve, 1, [f"max-context={CTX[0]}"] if CTX[0] else [])
        S.one(C.BASE, R.MODEL)                             # прогрев коротким запросом
        res["vram_ready_mib"] = P.vram_mib()
        for size in (SIZES + ([48000, 60000] if (CTX[0] or 0) > 61000 else [])
                     + ([80000, 100000, 120000] if (CTX[0] or 0) > 125000 else [])):
            prompt = build_prompt(size, f"{size}-{time.time():.0f}")
            cycles = []
            for i in range(3):
                j = R.judge(G[0])
                try:
                    r = one_long(prompt)
                except Exception as e:
                    r = {"error": repr(e)[:200]}
                r.update(judge_s=j, vram_mib=P.vram_mib(), warm=i > 0)
                cycles.append(r)
                R.say(f"  {size}: {json.dumps(r, ensure_ascii=False)}")
            ok = [c for c in cycles if "error" not in c]
            res["sizes"].append({"target": size, "cycles": cycles,
                                 "cold_ttft_s": ok[0]["ttft_s"] if ok and not ok[0]["warm"] else None,
                                 "warm_ttft_s": statistics.median(c["ttft_s"] for c in ok if c["warm"]) if len(ok) > 1 else None,
                                 "decode_tps": statistics.median(c["decode_tps"] for c in ok) if ok else None})
            OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        text = R.log_tail_from(start)
        res["engine_restarts"] = text.count("stopped unexpectedly")
        res["expert_cache"] = [{"experts": int(n), "gib": float(g)} for n, g in
                               R.re.findall(r"filling the GPU's expert cache \((\d+) experts, ([\d.]+) GiB", text)]
    finally:
        R.judge_unload()
        if C.up():
            C.stop()
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        R.say("готово")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        G[0] = int(sys.argv[2])
    if len(sys.argv) > 3:
        CTX[0] = int(sys.argv[3])
        OUT = P.LOGS / f"strata-long-ctx{CTX[0]}.json"
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4000)
