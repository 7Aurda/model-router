"""Проба режимов рассуждения qwen4 на 10 задачах gpqa_diamond (лимит ответа 30 000 токенов, контекст 32 768).

Ждёт, пока reruns_more.py закончит повторы QAT, останавливает его (повторы qwen4 в слабом режиме не нужны),
затем гоняет те же 10 задач в режимах: по умолчанию (think не задан), false, low, high, xhigh.
Задачи и вопросы — из лога первого прогона qwen4 (те же сообщения, что видела модель).
Журнал: logs/inspect/effort-probe.txt, итог: logs/inspect/effort-probe.json.
"""
import json, re, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

P.JOURNAL = P.LOGS / "effort-probe.txt"
say = P.say
OUT = P.LOGS / "effort-probe.json"
LEVELS = ["default", False, "low", "high", "xhigh"]
N = 10


def wait_qat_done():
    rr = P.LOGS / "reruns-more.txt"
    while True:
        text = rr.read_text(encoding="utf-8") if rr.exists() else ""
        if "gemma4:26b-a4b-it-qat · drop: [" in text or "'LLAMA_ARG_N_CPU_MOE': '10'" in text \
                or text.rstrip().endswith("готово"):
            return
        time.sleep(30)


def stop_reruns():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                          "? { $_.CommandLine -match 'reruns_more' } | % { taskkill /T /F /PID $_.ProcessId | Out-Null; $_.ProcessId }"],
                         capture_output=True, text=True).stdout.split()
    say(f"повторы остановлены после QAT (pid {out}); повторы qwen4 в слабом режиме отменены")
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "docker ps -a --filter name=inspect- -q | % { docker rm -f $_ } | Out-Null"], capture_output=True)


def load_samples():
    from inspect_ai.log import list_eval_logs, read_eval_log
    for info in list_eval_logs(str(P.STAGE1), recursive=False):
        h = read_eval_log(info, header_only=True)
        if h.status == "success" and h.eval.model == "ollama/qwen4-moe" and h.eval.task.endswith("gpqa_diamond"):
            log = read_eval_log(info)
            items = []
            for s in sorted(log.samples, key=lambda x: str(x.id))[:N]:
                msgs = [{"role": m.role, "content": m.text} for m in s.messages if m.role in ("system", "user")]
                first = next(iter(s.scores.values())).value
                items.append({"id": str(s.id), "target": str(s.target), "messages": msgs,
                              "first_run_correct": first == "C",
                              "first_run_truncated": s.output.choices[0].stop_reason == "max_tokens"})
            return items
    raise RuntimeError("лог gpqa qwen4 не найден")


def answer_letter(text):
    m = re.findall(r"ANSWER\s*:\s*\$?\(?([A-D])\b", text or "")
    return m[-1] if m else None


def main():
    say("ожидание конца повторов QAT")
    wait_qat_done()
    stop_reruns()
    items = load_samples()
    say(f"задачи: {[i['id'] for i in items]}; в 1-м прогоне решено {sum(i['first_run_correct'] for i in items)}, "
        f"обрезано {sum(i['first_run_truncated'] for i in items)}")
    P.set_ollama(P.qwen4_env())
    rows = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    done = {(r["level"], r["id"]) for r in rows}
    for level in LEVELS:
        for it in items:
            key = (str(level), it["id"])
            if key in done:
                continue
            body = {"model": "qwen4-moe", "messages": it["messages"], "stream": False,
                    "options": {"num_ctx": 32768, "num_predict": 30000}}
            if level != "default":
                body["think"] = level
            t = time.time()
            try:
                r, _ = P.post("/api/chat", body, timeout=3600)
                msg = r.get("message", {})
                letter = answer_letter(msg.get("content"))
                row = dict(level=str(level), id=it["id"], target=it["target"], answer=letter,
                           correct=letter == it["target"], done_reason=r.get("done_reason"),
                           tokens=r.get("eval_count"), thinking_chars=len(msg.get("thinking") or ""),
                           tok_s=round(r["eval_count"] / (r["eval_duration"] / 1e9), 1) if r.get("eval_duration") else None,
                           seconds=round(time.time() - t))
            except Exception as e:
                row = dict(level=str(level), id=it["id"], error=str(e)[:200], seconds=round(time.time() - t))
            rows.append(row); say(f"  {row}")
            OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        lv = [r for r in rows if r["level"] == str(level) and "error" not in r]
        if lv:
            say(f"ИТОГ {level}: верно {sum(r['correct'] for r in lv)}/{len(lv)}, обрезано "
                f"{sum(r['done_reason'] == 'length' for r in lv)}, токенов в среднем {sum(r['tokens'] for r in lv)//len(lv)}, "
                f"секунд в среднем {sum(r['seconds'] for r in lv)//len(lv)}")
    P.restore_ollama()
    say("готово")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        say(f"СБОЙ: {e!r}")
        P.restore_ollama()
