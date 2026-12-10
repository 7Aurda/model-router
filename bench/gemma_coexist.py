"""Раскладка gemma4:26b рядом с 4-битным судьёй (clef-q4).

Ждёт, пока сценарий pipeline.py дойдёт до лестницы Claude (видеокарта свободна),
потом перебирает: эксперты N слоёв gemma4 в ОЗУ × слои судьи на видеокарте.
Журнал: logs/inspect/gemma-coexist.txt, итог в logs/inspect/gemma-coexist.json.
Запуск: .venv\\Scripts\\python.exe bench\\gemma_coexist.py
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P                                       # noqa: E402
from router import policy                                  # noqa: E402

P.JOURNAL = P.LOGS / "gemma-coexist.txt"
say = P.say
TASKS = ("Переведи на английский: привет", "Почини падающий тест в CI",
         "Спроектируй архитектуру сервиса", "Сравни тарифы связи")


def wait_gpu_free():
    """Видеокарта свободна, когда сценарий начал лестницу (Ollama уже перезапущена им) или закончил."""
    while True:
        text = P.LOGS.joinpath("pipeline.txt").read_text(encoding="utf-8")
        if "стадия ladder: начало" in text or "стадия report: начало" in text:
            time.sleep(120)                                # дать лестнице перезапустить Ollama
            return
        time.sleep(60)


def main(src="gemma4:26b", name="gemma4-full", ns=(0, 4, 8, 12), gs=(0, 8, 16, 99), out="gemma-coexist.json", wait=True):
    if wait:
        say("ожидание лестницы Claude")
        wait_gpu_free()
    P.restore_ollama()
    info, _ = P.post("/api/show", {"model": src})
    blocks = next(v for k, v in info["model_info"].items() if k.endswith(".block_count"))
    mf = P.ROOT / "bench" / "modelfiles" / f"{name}.Modelfile"
    mf.write_text(f"FROM {src}\nPARAMETER num_gpu {blocks}\n", encoding="ascii")
    subprocess.run(["ollama", "create", name, "-f", str(mf)], check=True, capture_output=True)
    say(f"{src}: слоёв {blocks}")
    rows = []
    for n in ns:
        for g in gs:
            mf = P.ROOT / "bench" / "modelfiles" / f"clef-q4-g{g}.Modelfile"
            mf.write_text(f"FROM clef-q4\nPARAMETER num_gpu {g}\n", encoding="ascii")
            subprocess.run(["ollama", "create", f"clef-q4-g{g}", "-f", str(mf)], capture_output=True)
            P.set_ollama({"OLLAMA_MAX_LOADED_MODELS": "2", "LLAMA_ARG_N_CPU_MOE": str(n) if n else None,
                          "GGML_CUDA_NO_PINNED": "1"})
            try:
                tps0 = P.gen_speed(name)
                lat = [P.post("/v1/systemone", policy.build_request(t, f"clef-q4-g{g}"))[1] for t in TASKS]
                tps1 = P.gen_speed(name)
                tps2 = P.gen_speed(name)
                ps = json.load(urllib.request.urlopen(P.OLLAMA + "/api/ps"))
                loaded = {m["name"]: round(m.get("size_vram", 0) / 2**20) for m in ps["models"]}
                row = dict(n_cpu_moe=n, judge_gpu_layers=g, gemma_tok_s_alone=tps0,
                           gemma_tok_s_with_judge=[tps1, tps2], judge_s=[round(x, 2) for x in lat],
                           vram_mib=P.vram_mib(), loaded_vram_mib=loaded)
            except Exception as e:
                row = dict(n_cpu_moe=n, judge_gpu_layers=g, error=str(e)[:200])
            rows.append(row); say(f"  {row}")
            (P.LOGS / out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    P.restore_ollama()
    say("готово")


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "qat":
            main("gemma4:26b-a4b-it-qat", "gemma4-qat-full", (0, 4), (0, 8, 16, 99), "qat-coexist.json", wait=False)
        else:
            main()
    except Exception as e:
        say(f"СБОЙ: {e!r}")
        P.restore_ollama()
