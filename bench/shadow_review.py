"""Разбор пар теневого режима: хватает ли локального ответа там, где маршрутизатор оставил задачу на local.

Берёт logs/shadow.jsonl (пишет router/server.py после вашего «да» на вопрос о тени), каждую ещё не разобранную пару
отдаёт судье-Claude вслепую: ответы A и B в случайном порядке, без названий моделей. Судья говорит,
годится ли каждый ответ и какой лучше. Вердикты — logs/shadow-verdicts.jsonl, сводка по родам задач — на экран.

Как читать сводку по роду задач:
- local годится почти всегда → модели хватает, правила не трогаем;
- тень заметно лучше и это повторяется → этот род задач стоит поднимать сразу (правило, а не модель);
- плохи оба → дело в постановке задачи или инструкциях, ступень выше не спасает.

Запуск: .venv\\Scripts\\python.exe bench\\shadow_review.py [--judge opus] [--limit 20] [--summary]
Каждая пара — один вызов Claude по подписке; --limit ограничивает их число за запуск.
"""
import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from router import claude_bridge                           # noqa: E402

PAIRS = ROOT / "logs" / "shadow.jsonl"
VERDICTS = ROOT / "logs" / "shadow-verdicts.jsonl"

PROMPT = """Сравни два ответа на одну задачу пользователя. Модели не названы.

{history}Задача:
{task}
{work}
Ответ A:
{a}

Ответ B:
{b}

Ответ «годится», если пользователь может взять его в работу без переспроса: верно по существу,
выполняет то, что просили, без выдуманных фактов. Длина и стиль на оценку не влияют.
Верни одну строку JSON: {{"a_ok": true|false, "b_ok": true|false, "better": "A"|"B"|"equal", "why": "одно предложение"}}"""


def key(rec):
    return hashlib.sha256((rec["date"] + rec["time"] + rec["conv"] + rec["task"]).encode("utf-8")).hexdigest()[:16]


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge(rec, tier):
    local_first = random.Random(key(rec)).random() < 0.5
    a, b = (rec["local"], rec["shadow"]) if local_first else (rec["shadow"], rec["local"])
    history = f"Прежние ходы разговора:\n{rec['history']}\n\n" if rec.get("history") else ""
    work = (f"\nЧто было прочитано в проекте по задаче (вызовы инструментов и результаты; оба ответа опирались на это):\n"
            f"{rec['work']}\n") if rec.get("work") else ""
    text = claude_bridge.shadow(PROMPT.format(history=history, task=rec["task"], work=work, a=a, b=b), tier, "medium")
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"судья вернул не JSON: {text[:200]}")
    v = json.loads(match.group(0))
    local, shadow = ("a", "b") if local_first else ("b", "a")
    better = {"equal": "equal", "A": "local" if local_first else "shadow", "B": "shadow" if local_first else "local"}
    return {"local_ok": bool(v[f"{local}_ok"]), "shadow_ok": bool(v[f"{shadow}_ok"]),
            "better": better.get(v.get("better"), "equal"), "why": v.get("why", "")}


def summary():
    pairs = {key(r): r for r in read_jsonl(PAIRS)}
    by = collections.defaultdict(collections.Counter)
    for v in read_jsonl(VERDICTS):
        rec = pairs.get(v["key"])
        if not rec or "error" in v:
            continue
        domain = (rec.get("judge") or {}).get("domain") or "?"
        c = by[domain]
        c["пар"] += 1
        c["local годится"] += v["local_ok"]
        c["тень лучше"] += v["better"] == "shadow"
        c["local лучше"] += v["better"] == "local"
        c["плохи оба"] += not v["local_ok"] and not v["shadow_ok"]
    if not by:
        print("разобранных пар нет")
        return
    cols = ["пар", "local годится", "тень лучше", "local лучше", "плохи оба"]
    print("род задач | " + " | ".join(cols))
    for domain, c in sorted(by.items(), key=lambda x: -x[1]["пар"]):
        print(f"{domain} | " + " | ".join(str(c[k]) for k in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="opus", choices=sorted(claude_bridge.MODELS))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--summary", action="store_true", help="только сводка, без вызовов Claude")
    args = ap.parse_args()
    if not args.summary:
        done = {v["key"] for v in read_jsonl(VERDICTS)}
        todo = [r for r in read_jsonl(PAIRS) if "shadow" in r and key(r) not in done][:args.limit]
        print(f"пар к разбору: {len(todo)} (вызовов Claude {args.judge}: {len(todo)})")
        for rec in todo:
            out = {"key": key(rec), "judge_model": args.judge}
            try:
                out.update(judge(rec, args.judge))
            except Exception as error:
                out["error"] = repr(error)[:300]
            with open(VERDICTS, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(out)
    summary()


if __name__ == "__main__":
    main()
