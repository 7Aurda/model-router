"""Полный отчёт замеров → research/contest-results.html. Всё берётся из логов Inspect и файлов logs/inspect/*.json.
Запуск: .venv\\Scripts\\python.exe bench\\report_html.py
"""
import html, json, math, sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from pipeline import TASKS, CLAUDE_TASKS, LADDER, STAGE1, LOGS, results, state, local_status  # noqa: E402

CTX = "32 768 токенов у модели, 4 096 у судьи"
IQ4, BAL = "strata/qwen4-35b-a3b-ud-iq4_xs", "strata/qwen4-35b-a3b-balanced"
MODELS = ["gemma4:26b", "gemma4:26b-a4b-it-qat", "qwen4-moe", IQ4, BAL, "qwen3.8:27b"]
CMP = [m for m in MODELS if m != "qwen3.8:27b"]  # модели, которые сравниваются
import os
STRATA_BENCH = Path(os.environ.get("STRATA_BENCH_DIR", Path(__file__).resolve().parent.parent / "logs" / "strata-bench"))  # папка `strata bench run --out`
SHORT = {"gemma4:26b": "gemma4:26b", "gemma4:26b-a4b-it-qat": "gemma4 QAT", "qwen4-moe": "qwen4 35B-A3B",
         "qwen3.8:27b": "qwen3.8:27b (выбыла)",
         IQ4: "qwen4 · STRATA UD-IQ4_XS", BAL: "qwen4 · STRATA Balanced"}
WHAT = {"humaneval": "код: функция по описанию", "bigcodebench": "код: задачи с библиотеками",
        "bfcl": "вызов функций (инструменты)", "ifeval": "точное следование инструкции",
        "mmlu_pro": "знания, 14 областей", "gpqa_diamond": "наука, уровень аспиранта",
        "mgsm": "математика на русском", "drop": "чтение и расчёт по тексту"}
e = html.escape


def load(name):
    p = LOGS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def frac(r):
    n = len(r); k = sum(v[0] for v in r.values())
    return k, n


def cell_pct(r, best=False):
    k, n = frac(r)
    if not n:
        return "<td class=na>—</td>"
    p = k / n; se = math.sqrt(max(p * (1 - p), 1e-9) / n)
    return f"<td class='{'best' if best else ''}'>{100*p:.0f}%<small> ±{100*se:.0f} · {k}/{n}</small></td>"


def eval_stats():
    from inspect_ai.log import list_eval_logs, read_eval_log
    out = {}
    for info in list_eval_logs(str(STAGE1), recursive=False):
        h = read_eval_log(info, header_only=True)
        if h.status != "success" or (h.results and h.results.completed_samples < 40):
            continue
        m = h.eval.model.split("/", 1)[-1]; t = h.eval.task.split("/")[-1]
        sec = (datetime.fromisoformat(h.stats.completed_at) - datetime.fromisoformat(h.stats.started_at)).total_seconds()
        ot = sum(u.output_tokens for u in h.stats.model_usage.values())
        out[(m, t)] = (sec, ot, h.stats.started_at[:16])
    return out


def coexist_table(rows, label):
    if not rows:
        return "<p class=na>Не замерялось.</p>"
    ok = [r for r in rows if "error" not in r and r["vram_mib"] <= 23000 and max(r["judge_s"][1:]) <= 0.6]
    key = (lambda r: min(r.get("gemma_tok_s_with_judge") or [r.get("qwen4_tok_s", 0)]))
    rec = max(ok, key=key) if ok else None
    h = ["<table><tr><th>Слоёв экспертов модели в ОЗУ</th><th>Слоёв судьи на GPU</th><th>Модель одна, ток/с</th>"
         "<th>Модель после ответов судьи, ток/с</th><th>Судья: 1-й / следующие, с</th><th>Видеопамять, ГБ</th></tr>"]
    for r in rows:
        if "error" in r:
            h.append(f"<tr><td>{r['n_cpu_moe']}</td><td>{r['judge_gpu_layers']}</td><td colspan=4>сбой: {e(r['error'])}</td></tr>"); continue
        alone = r.get("gemma_tok_s_alone", r.get("qwen4_tok_s_before_judge"))
        after = r.get("gemma_tok_s_with_judge") or [r.get("qwen4_tok_s")]
        g = "все" if r["judge_gpu_layers"] == 99 else r["judge_gpu_layers"]
        js = r["judge_s"]; v = r["vram_mib"] / 1024
        cls = "rec" if r is rec else ("warn" if v > 23.4 else "")
        h.append(f"<tr class='{cls}'><td>{r['n_cpu_moe']}</td><td>{g}</td><td>{alone}</td><td>{' / '.join(map(str, after))}</td>"
                 f"<td>{js[0]:.1f} / {max(js[1:]):.2f}</td><td>{v:.1f}</td></tr>")
    h.append("</table>")
    if rec:
        h.append(f"<p class=note>Зелёная строка — самая быстрая {e(label)} при видеопамяти ≤ 22,5 ГБ (запас ≥ 1,5 ГБ) и ответе судьи ≤ 0,6 с. "
                 "Жёлтые — видеопамять впритык (&gt; 23,4 ГБ из 24,5): запаса нет — любой другой процесс на видеокарте (браузер, второй контекст) вытеснит модель.</p>")
    return "".join(h)


def gpqa_runs(log_dir):
    """{модель: (решено, обрезано по лимиту, всего)} по логам gpqa_diamond в log_dir."""
    from inspect_ai.log import list_eval_logs, read_eval_log
    out = {}
    if not Path(log_dir).exists():
        return out
    for info in list_eval_logs(str(log_dir), recursive=False):
        h = read_eval_log(info, header_only=True)
        if h.status != "success" or "gpqa" not in h.eval.task:
            continue
        log = read_eval_log(info)
        ok = sum(1 for x in log.samples if any(v.value == "C" for v in (x.scores or {}).values()))
        cut = sum(1 for x in log.samples if x.output and x.output.stop_reason == "max_tokens")
        out[h.eval.model.split("/", 1)[-1]] = (ok, cut, len(log.samples))
    return out


def strata_section():
    """Скорость qwen4 в STRATA: стандартный замер `strata bench run` (results.json по вариантам)."""
    runs = [("UD-IQ4_XS + MTP", "iq4xs-std"), ("Balanced + PLE Q8 + MTP", "balanced-mtp-on"),
            ("Balanced + PLE Q8, без MTP", "balanced-mtp-off"), ("Ultra + PLE Q8 + MTP", "ultra-std")]
    h = ["<h2 id=sb>3б. qwen4 в движке STRATA: скорость вариантов</h2>"
         "<p>Стандартный замер STRATA (<code>strata bench run</code>, протокол standard-v1): по 3 запроса на случай, ответ до 512 токенов, "
         "медиана. Генерация — по таймингу движка. Контекст 32K, KV int8, один запрос за раз, судьи в памяти нет. Метка: <b>замер</b>.</p>"
         "<table><tr><th>Вариант</th><th>Генерация, ток/с: короткий / 4K / 16K</th><th>Чтение промпта 4K / 16K, ток/с</th>"
         "<th>До 1-го токена при 16K, с</th><th>Встроенные проверки</th></tr>"]
    for name, d in runs:
        f = STRATA_BENCH / d / "results.json"
        if not f.exists():
            h.append(f"<tr><td>{e(name)}</td><td class=na colspan=4>нет замера</td></tr>"); continue
        r = json.loads(f.read_text(encoding="utf-8"))
        sm = {(x["case_id"], x["metric"]): x for x in r["summaries"] if x["phase"] == "performance"}
        g = lambda c, m: sm.get((c, m), {}).get("median")
        fmt = lambda v, k=0: "—" if v is None else f"{v:,.{k}f}".replace(",", " ")
        q = r.get("quality") or {}
        h.append(f"<tr><td>{e(name)}</td><td>{fmt(g('short','decode_tps'))} / {fmt(g('prompt-4k','decode_tps'))} / {fmt(g('prompt-16k','decode_tps'))}</td>"
                 f"<td>{fmt(g('prompt-4k','prompt_tps'))} / {fmt(g('prompt-16k','prompt_tps'))}</td>"
                 f"<td>{fmt(g('prompt-16k','ttft_s'), 2)}</td><td>{q.get('passed','?')}/{q.get('total','?')}</td></tr>")
    h.append("</table><p class=note>Ultra (28 ГБ) не помещается в 24 ГБ видеопамяти — часть экспертов в ОЗУ, отсюда вдвое ниже скорость; "
             "на 7 наборах не прогонялась. MTP (слой черновика) ускоряет генерацию примерно на треть, но замедляет чтение длинного промпта. "
             "Первый замер Balanced (11.12 02:30) шёл одновременно с загрузкой Ultra и дал чтение промпта 1 458 ток/с — в таблице повторный. "
             "Для сравнения с Ollama — таблица ниже: одна и та же проба для обоих движков.</p>")
    pr = load("speed-probe.json") or {}
    h.append("<h3>Единая проба скорости: Ollama и STRATA одним способом</h3>"
             "<p>Один и тот же запрос через OpenAI-совместимый API (<code>bench/speed_probe.py</code>): ответ до 512 токенов потоком, "
             "1 прогрев + 3 замера, медиана. Скорость = токены ответа (по usage сервера) / время между первым и последним фрагментом "
             "по часам клиента — одинаково для обоих движков; размышления тоже токены. Раскладки те же, что в прогонах качества "
             "(qwen4 в Ollama — часть экспертов в ОЗУ), судьи в памяти нет. Метка: <b>замер</b>.</p>")
    if not pr:
        h.append("<p class=na>Не замерялось.</p>")
    else:
        h.append("<table><tr><th>Движок · модель</th><th>Генерация, ток/с (медиана)</th><th>3 замера</th><th>Когда</th></tr>")
        for label, r in sorted(pr.items(), key=lambda kv: -kv[1]["decode_tps_median"]):
            h.append(f"<tr><td>{e(label)}</td><td><b>{r['decode_tps_median']:.0f}</b></td>"
                     "<td>" + " / ".join(str(round(x["decode_tps"])) for x in r["runs"]) + f"</td><td class=dim>{e(r['at'])}</td></tr>")
        h.append("</table>")
    return "".join(h)


def judge_eval_rows():
    """Сверка судьи с эталоном: v0 (критерии по роду работы) и v1 (по трудности)."""
    import random
    data = load("judge-eval-dataset.json")
    if not data:
        return []
    labels = {(r["task"], r["id"]): r["label"] for r in data}
    order = ["local", "glm", "haiku", "sonnet", "opus"]
    rows = []
    for name, file in (("v0 — род работы", "judge-eval-clef-q4.jsonl"), ("v1 — трудность", "judge-eval-clef-q4-v1.jsonl")):
        f = LOGS / file
        if not f.exists():
            continue
        recs = []
        for line in f.read_text(encoding="utf-8").splitlines():
            j = json.loads(line); a = j.get("answers", {}).get("tier") or {}
            l = labels[(j["task"], j["id"])]
            if l != "none" and a.get("choice") in order:
                recs.append((a["choice"], l, (a.get("probabilities") or {}).get("local", 0.0), a.get("confidence") or 0))
        n = len(recs)
        d = [order.index(p) - order.index(l) for p, l, _, _ in recs]
        sh = [l for _, l, _, _ in recs]; random.Random(7).shuffle(sh)
        shuf = sum(p == l for (p, _, _, _), l in zip(recs, sh))
        pos = [x[2] for x in recs if x[1] != "local"]; neg = [x[2] for x in recs if x[1] == "local"]
        auc = sum((a < b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
        conf = [x for x in recs if x[3] >= 0.9]
        rows.append((name, n, sum(x == 0 for x in d), sum(x < 0 for x in d), sum(x > 0 for x in d), shuf, auc,
                     len(conf), sum(p == l for p, l, _, _ in conf)))
    return rows


def main():
    s = state()
    res = {m: results(STAGE1, m) for m in MODELS}
    stats = eval_stats()
    P = []
    P.append("<h2 id=q>1. Качество: доля решённых задач</h2>"
             "<p>50 задач на набор, одни и те же у всех моделей (<code>--sample-shuffle 42</code>). ± — стандартная ошибка: "
             "при 50 задачах разница меньше ~10 пунктов может быть случайной. Зелёным — лучшая в строке. Метка: <b>замер</b>.</p>"
             "<table><tr><th>Набор</th><th>Что проверяет</th>" + "".join(f"<th>{e(SHORT[m])}</th>" for m in MODELS) + "</tr>")
    means = {m: [] for m in MODELS}
    for t in TASKS:
        vals = {m: (lambda k, n: k / n if n else None)(*frac(res[m].get(t, {}))) for m in MODELS}
        top = max(v for m, v in vals.items() if v is not None and m != "qwen3.8:27b")
        P.append(f"<tr><td><b>{t}</b></td><td class=dim>{WHAT[t]}</td>" +
                 "".join(cell_pct(res[m].get(t, {}), best=(vals[m] == top and m != "qwen3.8:27b")) for m in MODELS) + "</tr>")
        for m in MODELS:
            if vals[m] is not None:
                means[m].append((t, vals[m]))
    for label, keep in (("Среднее по 7 наборам без gpqa (общие для всех, включая STRATA)", lambda t: t != "gpqa_diamond"),
                        ("Среднее по 7 наборам (без bfcl — Claude его не проходит)", lambda t: t != "bfcl"),
                        ("Среднее по всем 8 наборам", lambda t: True)):
        row = []
        for m in MODELS:
            v = [x for t, x in means[m] if keep(t)]
            row.append(f"<td><b>{100*sum(v)/len(v):.1f}%</b></td>" if len(v) == sum(1 for t in TASKS if keep(t)) else "<td class=na>неполно</td>")
        P.append(f"<tr class=sum><td colspan=2>{label}</td>{''.join(row)}</tr>")
    P.append("</table><p class=note>qwen3.8:27b выбыла 08.12 (заменена на qwen4); у неё пройдены только 2 набора — оставлены для справки. qwen4 в STRATA: те же 50 задач и тот же лимит 16 384, сервер STRATA 0.2.29 (движок 0.1.77) через OpenAI-совместимый API; gpqa у STRATA есть при обоих лимитах — 16 384 (здесь) и 30 000 (таблица 1а).</p>")

    # gpqa с большим лимитом ответа
    first, long = gpqa_runs(STAGE1), gpqa_runs(LOGS / "gpqa30k")
    P.append("<h2 id=g30>1а. gpqa_diamond с лимитом ответа 30 000 токенов</h2>"
             "<p>В 1-м прогоне ответ ограничен 16 384 токенами, и длинные рассуждения обрезались — модель не успевала дать ответ, "
             "задача шла в проваленные. Здесь те же 50 задач с лимитом 30 000 (контекст модели 32 768). Метка: <b>замер</b>.</p>"
             "<table><tr><th>Модель</th><th>Лимит 16 384: решено</th><th>обрезано</th><th>Лимит 30 000: решено</th><th>обрезано</th></tr>")
    for m in CMP:
        f = first.get(m); g = long.get(m)
        fc = f"<td>{f[0]}/{f[2]}</td><td>{f[1]}</td>" if f else "<td class=na colspan=2>не прогонялся</td>"
        gc = (f"<td><b>{g[0]}/{g[2]}</b></td><td>{g[1]}</td>" if g else
              ("<td class=na colspan=2>не прогонялась (в 1-м прогоне обрезано мало)</td>" if m == "qwen4-moe" else "<td class=na colspan=2>прогон не завершён</td>"))
        P.append(f"<tr><td>{e(SHORT[m])}</td>{fc}{gc}</tr>")
    P.append("</table><p class=note>Таблицы 1–2 считаются по 1-му прогону (лимит 16 384) для всех моделей одинаково; "
             "эта таблица показывает, сколько модель теряла на лимите.</p>")

    # стабильность
    base = local_status()
    trio = CMP
    again = {m: results(LOGS / "reruns", m) for m in trio}
    P.append("<h2 id=st>2. Стабильность: решено 3 раза из 3</h2>"
             "<p>Каждую задачу, решённую в 1-м прогоне, модель прошла ещё 2 раза. В ячейке — решено 3 из 3 (из 50) "
             "и сколько «решённых» оказались нестабильными. Это честнее таблицы 1: случайные удачи отсеяны. Метка: <b>замер</b>.</p>"
             "<table><tr><th>Набор</th>" + "".join(f"<th>{e(SHORT[m])}</th>" for m in trio) + "</tr>")
    stable = {m: [] for m in trio}
    for t in CLAUDE_TASKS:
        row = []
        for m in trio:
            fr = res[m].get(t, {}); ag = again[m].get(t, {})
            if not fr:
                row.append("<td class=na>набор не прогонялся</td>"); continue
            k1 = sum(v[0] for v in fr.values())
            if k1 and not ag:
                row.append("<td class=na>повтор не сделан</td>"); continue
            k3 = sum(1 for i, v in fr.items() if v[0] and len(v + ag.get(i, [])) >= 3 and all(v + ag.get(i, [])))
            stable[m].append(k3 / max(len(fr), 1))
            row.append(f"<td>{k3}/{len(fr)} <small>нестабильных {k1 - k3}</small></td>")
        P.append(f"<tr><td>{t}</td>{''.join(row)}</tr>")
    P.append("<tr class=sum><td>Среднее, 3 из 3</td>" + "".join(
        f"<td>{100*sum(stable[m])/len(stable[m]):.1f}%</td>" if len(stable[m]) == len(CLAUDE_TASKS) else "<td class=na>неполно</td>"
        for m in trio) + "</tr></table>")

    # время
    P.append("<h2 id=sp>3. Время и объём ответа на наборах</h2>"
             "<p>Минуты на весь набор (50 задач) и сколько токенов модель написала. Больше токенов — дольше «думает». "
             "Метка: <b>замер</b>, но сравнимы не все ячейки — см. примечание.</p>"
             "<table><tr><th>Набор</th>" + "".join(f"<th>{e(SHORT[m])}<br><small>мин · тыс. токенов</small></th>" for m in CMP) + "</tr>")
    for t in TASKS:
        cells = []
        for m in CMP:
            x = stats.get((m, t))
            cells.append(f"<td>{x[0]/60:.0f} · {x[1]/1000:.0f}</td>" if x else "<td class=na>—</td>")
        P.append(f"<tr><td>{t}</td>{''.join(cells)}</tr>")
    P.append("</table><p class=note>Не сравнимы: humaneval и bigcodebench у QAT шли ночью параллельно с qwen3.8 (общая видеокарта) — "
             "время завышено. qwen4 работала с 10 слоями экспертов в ОЗУ (67 ток/с против ~150–188 у gemma4 целиком на GPU). "
             "qwen4 пишет в 2–4 раза меньше токенов, поэтому по времени на набор близка к gemma4, несмотря на втрое меньшую скорость. "
             "STRATA: Balanced догонял 5 наборов после перезагрузки Windows 12.12 — условия те же.</p>")

    # память
    probe = load("effort-probe.json") or []
    if probe:
        P.append("<h2 id=qe>3а. qwen4: режимы размышления (think)</h2>"
                 "<p>10 первых задач gpqa_diamond (по id), каждая в каждом режиме один раз; лимит ответа 30 000. "
                 "temperature 1 — разница в 1 задачу случайна. Метка: <b>замер</b>, выборка мала.</p>"
                 "<table><tr><th>Режим</th><th>Верно</th><th>Обрезано</th><th>Токенов в среднем</th><th>Секунд в среднем</th></tr>")
        names = {"default": "по умолчанию (high)", "False": "без размышлений", "low": "low", "high": "high (явно)", "xhigh": "xhigh"}
        for lv in ["False", "low", "default", "high", "xhigh"]:
            r = [x for x in probe if str(x["level"]) == lv]
            if r:
                P.append(f"<tr><td>{names[lv]}</td><td>{sum(x['correct'] for x in r)}/{len(r)}</td>"
                         f"<td>{sum(x['done_reason'] == 'length' for x in r)}</td><td>{sum(x['tokens'] for x in r)//len(r)}</td>"
                         f"<td>{sum(x['seconds'] for x in r)//len(r)}</td></tr>")
        P.append("</table><p class=note>Режимы с размышлением дают 7–8 из 10; xhigh дороже и не точнее. Полный прогон на xhigh не делался.</p>")

    P.append(strata_section())

    P.append("<h2 id=mem>4. Работа рядом с 4-битным судьёй (одновременно в видеопамяти)</h2>"
             "<p>RTX 4090: 24,5 ГБ, из них ~1,2 ГБ занято системой. Судья: <code>clef-q4</code> (Clef-flash 9B, Q4_K_M, 7,4 ГБ). "
             "«Слоёв экспертов в ОЗУ» — сколько слоёв MoE-экспертов вынесено в оперативную память (<code>LLAMA_ARG_N_CPU_MOE</code>): "
             "меньше видеопамяти, ниже скорость. Скорость — на коротком ответе (300 токенов). Память под контекст ({CTX}) Ollama резервирует сразу при загрузке, она уже входит в цифры; контекст длиннее потребует больше. Метка: <b>замер</b>.</p>".replace('{CTX}', CTX))
    P.append("<h3>gemma4:26b</h3>" + coexist_table(load("gemma-coexist.json"), "gemma4:26b"))
    P.append("<h3>gemma4 QAT</h3>" + coexist_table(load("qat-coexist.json"), "QAT"))
    P.append("<h3>qwen4 35B-A3B</h3>")
    lay = [l for l in (LOGS / "pipeline.txt").read_text(encoding="utf-8").splitlines() if "qwen4 N_CPU_MOE=" in l]
    P.append("<p>Модель одна (без судьи), 41 слой: " + "; ".join(e(l.split("|", 1)[1].strip().replace("qwen4 ", "")) for l in lay) +
             ". Целиком на видеокарту не помещается (36 ГБ).</p>")
    P.append(coexist_table(s.get("coexist"), "qwen4"))
    P.append("<p class=note>Без судьи в памяти (режим «по одной модели», как сейчас): gemma4:26b — 186–189 ток/с, но каждая смена "
             "судья↔модель стоит 4–12 с перезагрузки. Разница 188 → ~150 ток/с в таблицах выше, вероятно, из-за "
             "<code>GGML_CUDA_NO_PINNED=1</code> в этом замере — <b>не проверено</b>.</p>")

    # судья
    jq = s.get("judge_q4") or []
    P.append("<h2 id=j>5. 4-битный судья против полного (Q8)</h2>"
             "<p>7 пробных задач; показано наибольшее расхождение вероятностей и совпал ли выбор. Метка: <b>замер</b>.</p>"
             "<table><tr><th>Задача</th><th>Ярус: расхождение</th><th>Effort</th><th>Область</th><th>Выбор совпал</th></tr>")
    for r in jq:
        same = all(r[k + "_same_top"] for k in ("tier", "effort", "domain"))
        P.append(f"<tr><td>{e(r['task'])}…</td><td>{r['tier']:.3f}</td><td>{r['effort']:.3f}</td><td>{r['domain']:.3f}</td>"
                 f"<td>{'да' if same else '<b>нет</b>'}</td></tr>")
    P.append("</table><p class=note>Во всех 7 задачах выбор одинаковый. Формально проверка «не прошла»: наибольшее расхождение 0,051 "
             "при пороге 0,05, который я назначил без обоснования.</p>")

    # лестница
    steps = [f"{m}-{x}" for m, x in LADDER]
    cres = {st: results(LOGS / "claude" / st, st) for st in steps + ["haiku-low", "sonnet-low"]}
    jr = judge_eval_rows()
    if jr:
        P.append("<h2 id=je>5а. Судья против эталона: угадывает ли ярус</h2>"
                 "<p>350 задач, метка = самый дешёвый ярус, решивший задачу (local = gemma4 3 из 3, иначе первая ступень Claude). "
                 "Судья clef-q4, тот же запрос, что в маршрутизаторе. «Ниже нужного» — задача провалится, «выше» — переплата. "
                 "AUC — насколько вероятность «local» отделяет задачи local от остальных (0,5 — случайно). Метка: <b>замер</b>.</p>"
                 "<table><tr><th>Критерии</th><th>Точно</th><th>Ниже нужного</th><th>Выше нужного</th><th>Точно на перемешанных метках</th>"
                 "<th>AUC «local»</th><th>Уверенность ≥ 0,90: отправлено / из них точно</th></tr>")
        for name, n, ex, un, ov, sh, auc, kc, kok in jr:
            P.append(f"<tr><td>{name}</td><td>{100*ex/n:.0f}%</td><td>{100*un/n:.0f}%</td><td>{100*ov/n:.0f}%</td>"
                     f"<td>{100*sh/n:.0f}%</td><td>{auc:.2f}</td><td>{kc} / {kok}</td></tr>")
        P.append("</table><p class=note>Правило «всегда local» даёт 79% точно. Вывод (решение 10.12.2026): судья выбирает ярус слабо, "
                 "поэтому маршрутизатор работает каскадом — задача начинается на local, выше идёт по уверенной (≥ 0,90) подсказке судьи "
                 "или по слову пользователя «выше». Критерии v1 писались после просмотра результатов v0 — возможна подгонка.</p>")

    P.append(f"<h2 id=c>6. Лестница Claude (вариант C, от {e(SHORT[s['best_local']])})</h2>"
             "<p>Задачи, которые лучшая локальная не решила 3 из 3, шли по ступеням от дешёвой к дорогой; "
             "в ячейке — где задача решена впервые. Метка: <b>замер</b>.</p>"
             "<table><tr><th>Набор</th><th>Не решено локальной</th>" + "".join(f"<th>{st.replace('-', '·')}</th>" for st in steps) + "<th>никто</th></tr>")
    tot = Counter(); total_uns = 0
    for t in CLAUDE_TASKS:
        uns = [i for i, ok in base[t].items() if not ok]; total_uns += len(uns)
        c = Counter(next((st for st in steps if cres[st].get(t, {}).get(i, [False])[0]), "никто") for i in uns)
        assert sum(c.values()) == len(uns)
        tot.update(c)
        P.append(f"<tr><td>{t}</td><td>{len(uns)}</td>" + "".join(f"<td>{c[st] or ''}</td>" for st in steps) + f"<td>{c['никто'] or ''}</td></tr>")
    P.append(f"<tr class=sum><td>Итого</td><td>{total_uns}</td>" + "".join(f"<td>{tot[st]}</td>" for st in steps) + f"<td>{tot['никто']}</td></tr></table>")
    P.append("<p class=note>Ступени high и max получают только то, что не решил medium, — их низкая доля говорит о трудности задач, а не о слабости effort.</p>")

    P.append("<h3>Контроль: справляется ли Claude с тем, что локальная уже решает</h3>"
             "<table><tr><th>Ступень</th><th>Решено из задач, решённых локальной 3 из 3</th></tr>")
    for st in ("haiku-medium", "sonnet-medium", "opus-medium", "haiku-low", "sonnet-low"):
        k = n = 0; per = []
        for t in CLAUDE_TASKS:
            kk = nn = 0
            for i, runs in cres[st].get(t, {}).items():
                if base[t].get(i):
                    nn += 1; kk += runs[0]
            if nn:
                per.append(f"{t} {kk}/{nn}")
            k += kk; n += nn
        P.append(f"<tr><td>{st.replace('-', '·')}</td><td><b>{k}/{n}</b> <small>{' · '.join(per)}</small></td></tr>")
    P.append("</table><p class=note>effort low проверялся на задачах, уже решённых на medium (в основном простых); "
             "все решены — для простых задач low, вероятно, достаточно, выборка мала.</p>")

    calls = Counter(); cost = 0.0
    for line in (LOGS / "claude-calls.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line); calls[r["model"]] += 1; cost += r.get("cost_usd") or 0
    P.append(f"<p>Вызовов Claude: {', '.join(f'{m} {n}' for m, n in calls.items())}. "
             f"По ценам API это было бы ${cost:.2f}; фактически — из лимитов подписки, ошибок и упора в лимит не было.</p>")

    # диск
    d0 = len(P)  # раздел «Диск» называет другие проекты на машине — в публикуемый отчёт не идёт
    P.append("<h2 id=d>7. Модели на диске</h2><p>Из <code>ollama list</code>. Метка: <b>из источника</b>; "
             "варианты, созданные из другой модели (<code>FROM</code> в Modelfile), используют её файл весов — место не удваивается.</p><table><tr><th>Модель</th><th>Размер</th><th>Где используется</th></tr>")
    import subprocess
    lst = subprocess.run(["ollama", "list"], capture_output=True, text=True, encoding="utf-8").stdout.splitlines()[1:]
    # где модели используются на этой машине — локальный файл (называет другие проекты), не публикуется
    f = ROOT / "local" / "disk-usage.json"
    use = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for l in lst:
        parts = l.split()
        if len(parts) < 4:
            continue
        name = parts[0]; size = parts[2] + " " + parts[3]
        u = next((v for k, v in sorted(use.items(), key=lambda kv: -len(kv[0])) if k in name), "")
        P.append(f"<tr><td><code>{e(name)}</code> <small class=dim>{parts[1]}</small></td><td>{size}</td><td>{e(u)}</td></tr>")
    P.append("</table>")

    d1 = len(P)
    P.append("<h2 id=n>8. Чего не измерено</h2><ul>"
             "<li>Длинный контекст (тысячи токенов от OpenCode/Hermes) рядом с судьёй — видеопамять может не хватить в «впритык»-раскладках.</li>"
             "<li>Повторы (стабильность) у qwen4 в Ollama (кроме bigcodebench) — таблица 2 у неё неполная. У обоих вариантов STRATA повторы сделаны по всем 7 наборам.</li>"
             "<li>Скорость: единая проба одна (код Python, 512 токенов, медиана 3 прогонов) — на длинном контексте движки одной пробой не сравнивались.</li>"
             "<li>gemma4 в STRATA не проверялась (у STRATA нет семейства gemma4). Ultra на 7 наборах не прогонялась.</li>"
             "<li>Судья на живых задачах из OpenCode/Hermes (сверка шла на задачах из тестовых наборов).</li>"
             "<li>Русский язык помимо mgsm; агентная работа с инструментами в живом OpenCode/Hermes.</li>"
             "<li>GLM — нет ключа.</li></ul>")

    now = datetime.now().strftime("%d.%m.%Y %H:%M")
    for public in (True, False):
        body = P[:d0] + P[d1:] if public else P
        nav = NAV.replace("<a href=#d>Диск</a>", "") if public else NAV
        page = PAGE.format(now=now, nav=nav, body="".join(body))
        out = ROOT / "research" / "contest-results.html" if public else LOGS / "contest-results-full.html"
        out.write_text(page, encoding="utf-8")
        print(out)


NAV = "<nav><a href=#q>Качество</a><a href=#g30>gpqa 30k</a><a href=#st>Стабильность</a><a href=#sp>Время</a><a href=#qe>qwen4 effort</a><a href=#sb>STRATA</a><a href=#mem>Рядом с судьёй</a><a href=#j>Судья Q4</a><a href=#je>Судья vs эталон</a><a href=#c>Claude</a><a href=#d>Диск</a><a href=#n>Не измерено</a></nav>"
PAGE = """<!DOCTYPE html><html lang=ru><head><meta charset=utf-8><title>Замеры моделей — model-router</title>
<style>
:root{{--bg:#fff;--fg:#1b1b1f;--dim:#6b6b76;--line:#e4e4ea;--best:#e3f4e8;--rec:#d6f0dd;--warn:#fff4d6;--accent:#2b5fd9}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16161a;--fg:#e8e8ee;--dim:#9a9aa6;--line:#2c2c34;--best:#1f3a29;--rec:#1d4a2c;--warn:#4a3d16;--accent:#8fb0ff}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif;max-width:1180px;margin:0 auto;padding:24px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:19px;margin:36px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}} h3{{font-size:16px;margin:20px 0 6px}}
table{{border-collapse:collapse;width:100%;margin:8px 0;font-variant-numeric:tabular-nums}}
th,td{{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}} th{{font-weight:600;font-size:13px}}
small{{color:var(--dim)}} .dim{{color:var(--dim);font-size:13px}} .na{{color:var(--dim)}} .best{{background:var(--best);font-weight:600}}
tr.rec td{{background:var(--rec);font-weight:600}} tr.warn td{{background:var(--warn)}} tr.sum td{{font-weight:600;border-top:2px solid var(--fg)}}
.note{{color:var(--dim);font-size:13px}} nav a{{color:var(--accent);margin-right:14px}} code{{font-size:13px}}
</style></head><body>
<h1>Замеры моделей для маршрутизатора</h1>
<p class=dim>Собрано {now} скриптом <code>bench/report_html.py</code> из логов <code>logs/inspect</code>. Inspect AI + inspect_evals, RTX 4090 24 ГБ, 64 ГБ ОЗУ, Ollama 0.40.21, STRATA 0.2.29 (github Niko1221/Strata).</p>
{nav}
{body}
</body></html>"""


if __name__ == "__main__":
    main()
