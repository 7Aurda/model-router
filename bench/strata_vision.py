"""Замер: STRATA с картинками на процессоре (--vision cpu) на раскладке связки.

  .venv\\Scripts\\python.exe bench\\strata_vision.py [cpu|gpu|off]

Судья уже должен быть в памяти (связка поднята scripts/start_stack.py): скрипт перезапускает только STRATA
с тем же запасом и контекстом, что и автозапуск, плюс --vision. Меряет видеопамять, скорость текста до и после
картинок, время ответа на маленькую картинку и на скриншот 1920×1080 с текстом. STRATA остаётся запущенной
в новом режиме; настройки запуска пресета переписываются (копию делает тот, кто запускает замер).
Итог — logs/inspect/strata-vision-<режим>.json.
"""
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P                                       # noqa: E402
import strata_ctl as C                                     # noqa: E402
import strata_reserve as R                                 # noqa: E402

RESERVE, CONTEXT = 6500, 65536                             # как scripts/start_stack.py


def small_image():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (640, 360), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 300, 300], fill="red")
    d.ellipse([360, 80, 600, 320], fill="blue")
    d.text((60, 310), "TEMPO 128 BPM", fill="black", font=ImageFont.truetype("arial.ttf", 40))
    return img, "Что на картинке: фигуры, цвета, надпись? Одной строкой.", ["красн", "син", "128"]


def screenshot():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1920, 1080), (245, 245, 245))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype("arial.ttf", 22)
    names = ["Documents", "Downloads", "Pictures", "Program Files", "ProgramData", "Temp", "Windows", "Users"]
    for i, name in enumerate(names):
        y = 120 + i * 40
        d.text((80, y), name, fill="black", font=font)
        d.text((700, y), f"1{i}.12.2026 10:0{i}", fill=(90, 90, 90), font=font)
        d.text((1100, y), "Папка с файлами", fill=(90, 90, 90), font=font)
    d.text((80, 60), "Этот компьютер > Локальный диск (C:)", fill="black", font=font)
    return img, "Это скриншот проводника. Перечисли имена папок сверху вниз через запятую.", ["Documents", "Windows", "Users"]


def b64(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def chat(content, max_tokens):
    body = {"model": R.MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}
    t = time.time()
    request = urllib.request.Request(C.BASE + "/chat/completions", json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json", **C.headers()})
    with urllib.request.urlopen(request, timeout=900) as response:
        r = json.load(response)
    return r, time.time() - t


def text_speed(tag):
    out = []
    for _ in range(3):
        r, s = chat("Напиши 400 слов о синтезаторах.", 1500)
        out.append(round(r["usage"]["completion_tokens"] / s, 1))
    R.say(f"  текст {tag}: {out} ток/с, видеопамять {P.vram_mib()} МиБ")
    return out


def image_case(make):
    img, question, must = make()
    content = [{"type": "text", "text": question},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(img)}}]
    runs = []
    for i in range(2):
        r, s = chat(content, 4000)
        msg = r["choices"][0]["message"]
        answer = (msg.get("content") or "").strip()
        runs.append({"s": round(s, 1), "prompt_tokens": r["usage"].get("prompt_tokens"),
                     "completion_tokens": r["usage"].get("completion_tokens"), "answer": answer[:300],
                     "found": [m for m in must if m.lower() in answer.lower()], "vram_mib": P.vram_mib()})
        R.say(f"  картинка {img.size}: {json.dumps(runs[-1], ensure_ascii=False)}")
    return {"size": list(img.size), "must": must, "runs": runs}


def main(mode):
    out = P.LOGS / f"strata-vision-{mode}.json"
    res = {"started": time.strftime("%Y-%m-%d %H:%M"), "vision": mode, "reserve_mib": RESERVE, "context": CONTEXT,
           "ollama": R.json.load(urllib.request.urlopen(P.OLLAMA + "/api/ps", timeout=10)).get("models", [])}
    res["ollama"] = [m["name"] for m in res["ollama"]]
    if not any(n.startswith("clef-q4") for n in res["ollama"]):
        raise SystemExit("судья не в памяти: сначала scripts/start_stack.py")
    if C.up():
        C.stop()
    time.sleep(5)
    start = R.log_size()
    R.say(f"  STRATA: запуск, запас {RESERVE}, контекст {CONTEXT}, vision {mode}")
    R.subprocess.run([C.CMD, "launch", "--preset", C.PRESET, "--vision", mode, "--set", f"vram-reserve-mib={RESERVE}",
                      "--set", f"max-context={CONTEXT}", "--yes", "--no-tui"], check=True, capture_output=True,
                     timeout=900)
    t = time.time()
    while not C.up():
        if time.time() - t > 900:
            raise SystemExit("STRATA не поднялась за 15 минут")
        time.sleep(5)
    res["ready_s"] = round(time.time() - t, 1)
    res["vram_ready_mib"] = P.vram_mib()
    try:
        res["text_before"] = text_speed("до картинок")
        if mode != "off":
            res["images"] = [image_case(small_image), image_case(screenshot)]
        res["text_after"] = text_speed("после картинок")
    finally:
        text = R.log_tail_from(start)
        res["engine_restarts"] = text.count("stopped unexpectedly")
        res["expert_cache"] = [{"experts": int(n), "gib": float(g)} for n, g in
                               R.re.findall(r"filling the GPU's expert cache \((\d+) experts, ([\d.]+) GiB", text)]
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        R.say(f"готово: {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "cpu")
