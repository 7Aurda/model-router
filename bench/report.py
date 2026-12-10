"""Сводка соревнования → research/contest-results.md (замер; источник — логи Inspect в logs/inspect)."""
import json, math, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from pipeline import LOCALS, TASKS, CLAUDE_TASKS, LADDER, STAGE1, LOGS, results, state  # noqa: E402


def pct(r):
    n = len(r); k = sum(v[0] for v in r.values())
    if not n:
        return "—"
    se = math.sqrt(max(k / n * (1 - k / n), 1e-9) / n)
    return f"{100 * k / n:.0f}% ±{100 * se:.0f} ({k}/{n})"


def main():
    s = state()
    lines = ["# Соревнование моделей: итоги", "",
             "Замер, Inspect AI + inspect_evals; 50 задач на набор (`--sample-shuffle 42`), одинаковые у всех локальных моделей. "
             "±  — стандартная ошибка; разница меньше двух ошибок может быть случайной.", "",
             "## Локальные модели", "", "| Набор | " + " | ".join(LOCALS) + " |", "|---|" + "---|" * len(LOCALS)]
    res = {m: results(STAGE1, m) for m in LOCALS}
    for t in TASKS:
        lines.append(f"| {t} | " + " | ".join(pct(res[m].get(t, {})) for m in LOCALS) + " |")
    if s.get("best_local"):
        lines += ["", f"Лучшая по 7 наборам без BFCL: **{s['best_local']}**."]
    if s.get("qwen4_n_cpu_moe") is not None:
        lines += ["", f"qwen4 в соревновании: `LLAMA_ARG_N_CPU_MOE={s['qwen4_n_cpu_moe']}` из {s.get('qwen4_blocks')} слоёв."]
    if s.get("coexist"):
        lines += ["", "## qwen4 + 4-битный судья вместе", "", "| Слоёв экспертов qwen4 в ОЗУ | Слоёв судьи на GPU | qwen4, ток/с | Судья, с | Видеопамять, МиБ | В памяти |",
                  "|---|---|---|---|---|---|"]
        for r in s["coexist"]:
            if "error" in r:
                lines.append(f"| {r['n_cpu_moe']} | {r['judge_gpu_layers']} | сбой: {r['error']} | | | |")
            else:
                lines.append(f"| {r['n_cpu_moe']} | {r['judge_gpu_layers']} | {r['qwen4_tok_s']} | {r['judge_s']} | {r['vram_mib']} | {', '.join(r['loaded'])} |")
    if s.get("ladder_solved_at") is not None:
        lines += ["", "## Лестница Claude (вариант C)", "",
                  "Где решена задача, которую лучшая локальная не решила 3 из 3 (самая дешёвая ступень):", "",
                  "| Набор | " + " | ".join(f"{m}·{e}" for m, e in LADDER) + " | не решено никем |", "|---|" + "---|" * (len(LADDER) + 1)]
        at = Counter()
        for key, (m, e) in s["ladder_solved_at"].items():
            at[(key.split("|")[0], m, e)] += 1
        for t in CLAUDE_TASKS:
            lines.append(f"| {t} | " + " | ".join(str(at[(t, m, e)]) for m, e in LADDER) + " | |")
        lines += ["", "Контроль (задачи, решённые лучшей локальной 3 из 3) и effort low:", ""]
        for d in sorted((LOGS / "claude").glob("*")):
            r = results(d, d.name)
            lines.append(f"- {d.name}: " + "; ".join(f"{t} {pct(v)}" for t, v in r.items()))
        lines += ["", f"Вызовов Claude: {s.get('ladder_spent')}"]
    out = ROOT / "research" / "contest-results.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
