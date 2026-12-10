"""Сводки замеров для публикации → results/. Без текстов задач тестовых наборов
(авторы GPQA просят не публиковать вопросы открытым текстом; сырые логи Inspect остаются в logs/, он в .gitignore).
Запуск: .venv\\Scripts\\python.exe bench\\export_results.py
"""
import json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "logs" / "inspect", ROOT / "results"
COPY = ["gemma-coexist.json", "qat-coexist.json", "effort-probe.json", "pipeline-state.json", "claude-calls.jsonl",
        "judge-eval-clef-q4.jsonl", "judge-eval-clef-q4-v1.jsonl"]


def main():
    OUT.mkdir(exist_ok=True)
    for name in COPY:
        shutil.copy2(SRC / name, OUT / name)
    rows = json.loads((SRC / "judge-eval-dataset.json").read_text(encoding="utf-8"))
    labels = [{k: r[k] for k in ("task", "id", "label", "label_effort")} for r in rows]
    (OUT / "judge-eval-labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    texts = {r["text"][:80] for r in rows}
    for f in OUT.iterdir():  # проверка: ни одного начала текста задачи в выгрузке
        body = f.read_text(encoding="utf-8")
        leaked = [t for t in texts if len(t) > 30 and t in body]
        assert not leaked, (f.name, leaked[:1])
    print("results:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
