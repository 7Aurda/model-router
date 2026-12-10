"""Ночной конвейер соревнования: идёт сам, стадия за стадией, пишет журнал в logs/inspect/pipeline.txt.

Стадии (каждая отмечается в logs/inspect/pipeline-state.json и при перезапуске пропускается):
  wait_qat      — ждать конца прогона gemma4 QAT (8 наборов)
  retry_bfcl    — перепрогнать у gemma4:26b задачи BFCL, упавшие без mpmath
  qwen4_layout  — подобрать, сколько слоёв экспертов qwen4 держать в ОЗУ (скорость, без судьи)
  qwen4_contest — 8 наборов × 50 задач для qwen4 в подобранной раскладке
  coexist       — замер «qwen4 + урезанный судья вместе»: задержка судьи, скорость qwen4
  reruns        — лучшая локальная модель ещё 2 раза на решённых задачах (решено = 3 из 3)
  ladder        — лестница Claude (вариант C): haiku·medium → haiku·high → sonnet·medium → sonnet·high
                  → opus·medium → opus·high → opus·max, каждая ступень — только нерешённое ниже;
                  контроль: haiku и sonnet — 20 решённых локальной на набор, opus — 10; effort low —
                  10 решённых на medium на набор у haiku и sonnet
  report        — сводка research/contest-results.md
В конце настройки Ollama возвращаются к logs/ollama-env-before.json.
"""
import json, os, random, re, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs" / "inspect"
STAGE1 = LOGS / "stage1"
STATE = LOGS / "pipeline-state.json"
JOURNAL = LOGS / "pipeline.txt"
INSPECT = str(ROOT / ".venv" / "Scripts" / "inspect.exe")
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
OLLAMA_APP = r"C:\Users\User3\AppData\Local\Programs\Ollama\ollama app.exe"
OLLAMA = "http://127.0.0.1:11434"
sys.path.insert(0, str(ROOT))

LOCALS = ["gemma4:26b", "gemma4:26b-a4b-it-qat", "qwen4-moe"]
TASKS = {  # имя → аргументы inspect eval
    "humaneval": ["inspect_evals/humaneval"],
    "bigcodebench": ["inspect_evals/bigcodebench"],
    "bfcl": ["inspect_evals/bfcl", "-T", "categories=[live_simple,live_multiple,live_parallel,"
             "live_parallel_multiple,live_irrelevance,live_relevance,multi_turn_base]"],
    "ifeval": ["inspect_evals/ifeval"],
    "mmlu_pro": ["inspect_evals/mmlu_pro"],
    "gpqa_diamond": ["inspect_evals/gpqa_diamond"],
    "mgsm": ["inspect_evals/mgsm", "-T", "languages=[ru]"],
    "drop": ["inspect_evals/drop"],
}
CLAUDE_TASKS = [t for t in TASKS if t != "bfcl"]   # вызовы функций через подписку наружу не отдаются
LADDER = [("haiku", "medium"), ("haiku", "high"), ("sonnet", "medium"), ("sonnet", "high"),
          ("opus", "medium"), ("opus", "high"), ("opus", "max")]
CONTROL = {"haiku": 20, "sonnet": 20, "opus": 10}
CAP = {"haiku": 500, "sonnet": 450, "opus": 250}     # потолок вызовов на модель за всю лестницу
LOW_CONTROL = 10


# ---------- служебное ----------
def say(text):
    line = f"{time.strftime('%d.%m %H:%M')} | {text}"
    print(line, flush=True)
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save(key, value):
    s = state(); s[key] = value
    STATE.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def stage(name):
    def wrap(fn):
        def run():
            if name in state().get("done", []):
                say(f"стадия {name}: уже сделана, пропуск"); return
            say(f"стадия {name}: начало")
            fn()
            s = state(); s.setdefault("done", []).append(name)
            STATE.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
            say(f"стадия {name}: готово")
        run.__name__ = name
        return run
    return wrap


def set_ollama(env):
    """Перезапустить Ollama с переменными env (None — убрать). Пишет и в пользовательское окружение."""
    for k, v in env.items():
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"[Environment]::SetEnvironmentVariable('{k}', {('$null' if v is None else repr(str(v)))}, 'User')"],
                       check=False)
        if v is None: os.environ.pop(k, None)
        else: os.environ[k] = str(v)
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process 'ollama app','ollama' -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
    time.sleep(4)
    subprocess.Popen([OLLAMA_APP], env=os.environ.copy())
    for _ in range(60):
        try:
            urllib.request.urlopen(OLLAMA + "/api/version", timeout=2); break
        except Exception:
            time.sleep(1)
    say(f"Ollama перезапущена: {env}")


def restore_ollama():
    before = json.loads((ROOT / "logs" / "ollama-env-before.json").read_text(encoding="utf-8-sig"))
    env = {k: before.get(k) for k in ("OLLAMA_MAX_LOADED_MODELS", "LLAMA_ARG_CPU_MOE", "GGML_CUDA_NO_PINNED")}
    env["LLAMA_ARG_N_CPU_MOE"] = None
    set_ollama(env)


def post(path, body, timeout=900):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=timeout)); return r, time.time() - t


def vram_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def gen_speed(model):
    body = {"model": model, "prompt": "Напиши на Python функцию проверки палиндрома и три теста к ней.",
            "stream": False, "think": False, "options": {"num_predict": 300}}
    post("/api/generate", body)            # прогрев/загрузка
    r, wall = post("/api/generate", body)
    return round(r["eval_count"] / (r["eval_duration"] / 1e9), 1)


def inspect_eval(task, model, log_dir, extra, max_tokens=16384):
    cmd = [INSPECT, "eval", *TASKS[task], "--model", model, "--max-connections", "1", "--epochs", "1",
           "--max-tokens", str(max_tokens), "--log-dir", str(log_dir), "--display", "plain", *extra]
    env = os.environ.copy(); env.update(PYTHONIOENCODING="utf-8", OLLAMA_BASE_URL=OLLAMA + "/v1")
    t = time.time()
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = "\n".join(res.stdout.splitlines()[-25:])
    acc = re.findall(r"^(accuracy|mean|final_acc)\s+([\d.]+)", tail, re.M)
    say(f"  {model} · {task}: {acc[:1]} за {int(time.time() - t)} с, код {res.returncode}")
    return res.returncode


# ---------- разбор логов ----------
def solved(task, score):
    v = score.value
    if task == "ifeval":
        return bool(v.get("prompt_level_strict"))
    if isinstance(v, str):
        return v == "C"
    if isinstance(v, (int, float, bool)):
        return float(v) >= 1.0
    return False


def results(log_dir, model):
    """{task: {sample_id: [решено по эпохам]}} по всем успешным/частичным логам модели."""
    from inspect_ai.log import list_eval_logs, read_eval_log
    out = {}
    for info in list_eval_logs(str(log_dir), recursive=False):
        log = read_eval_log(info)
        if log.status != "success" or log.eval.model.split("/", 1)[-1] != model or not log.samples:
            continue
        task = log.eval.task.split("/")[-1]
        for s in log.samples:
            if s.error or not s.scores:
                continue
            ok = solved(task, next(iter(s.scores.values())))
            out.setdefault(task, {}).setdefault(str(s.id), []).append(ok)
    return out


def ids_arg(ids):
    return ["--sample-id", ",".join(sorted(ids))]


# ---------- стадии ----------
def done_tasks(model):
    from inspect_ai.log import list_eval_logs, read_eval_log
    out = set()
    for info in list_eval_logs(str(STAGE1), recursive=False):
        log = read_eval_log(info, header_only=True)
        if log.status == "success" and log.eval.model.split("/", 1)[-1] == model:
            out.add(log.eval.task.split("/")[-1])
    return out


@stage("finish_qat")
def finish_qat():
    """Допройти наборы gemma4 QAT, не законченные до перезагрузки 09.12 06:29."""
    restore_ollama()
    have = done_tasks("gemma4:26b-a4b-it-qat")
    for task in TASKS:
        if task not in have:
            inspect_eval(task, "ollama/gemma4:26b-a4b-it-qat", STAGE1,
                         ["--limit", "50", "--sample-shuffle", "42", "--time-limit", "900", "--fail-on-error", "0.2"])


@stage("retry_errors")
def retry_errors():
    """Задачи, упавшие сбоем (а не ошибкой модели), — перепрогнать: у gemma4 BFCL без mpmath, BigCodeBench при перезапуске Docker."""
    from inspect_ai.log import list_eval_logs, read_eval_log
    for info in list_eval_logs(str(STAGE1), recursive=False):
        log = read_eval_log(info)
        model = log.eval.model.split("/", 1)[-1]
        if log.status != "success" or model not in LOCALS or not log.samples:
            continue
        task = log.eval.task.split("/")[-1]
        ids = [str(x.id) for x in log.samples if x.error]
        if ids:
            say(f"  повтор упавших: {model} · {task}: {ids}")
            inspect_eval(task, log.eval.model, STAGE1, ids_arg(ids) + ["--time-limit", "900"])


@stage("qwen4_layout")
def qwen4_layout():
    for _ in range(240):                         # ждать загрузку qwen4 до 4 часов
        try:
            post("/api/show", {"model": "qwen4:35b-a3b"}, timeout=10); break
        except Exception:
            time.sleep(60)
    info, _ = post("/api/show", {"model": "qwen4:35b-a3b"})
    blocks = next(v for k, v in info["model_info"].items() if k.endswith(".block_count"))
    (ROOT / "bench" / "modelfiles").mkdir(exist_ok=True)
    mf = ROOT / "bench" / "modelfiles" / "qwen4-moe.Modelfile"
    mf.write_text("FROM qwen4:35b-a3b\n" + f"PARAMETER num_gpu {blocks}\n", encoding="ascii")
    subprocess.run(["ollama", "create", "qwen4-moe", "-f", str(mf)], check=True, capture_output=True)
    best = None
    for n in sorted({blocks, blocks * 3 // 4, blocks // 2, blocks * 3 // 8, blocks // 4}, reverse=True):
        set_ollama({"OLLAMA_MAX_LOADED_MODELS": "1", "LLAMA_ARG_N_CPU_MOE": str(n), "GGML_CUDA_NO_PINNED": "1"})
        try:
            tps = gen_speed("qwen4-moe"); vram = vram_mib()
        except Exception as e:
            say(f"  N_CPU_MOE={n}: сбой {e}"); continue
        say(f"  qwen4 N_CPU_MOE={n} из {blocks}: {tps} ток/с, видеопамять {vram} МиБ")
        if vram < 23300 and (best is None or tps > best[1]):
            best = (n, tps)
    if best is None:
        best = (blocks, 0)
    save("qwen4_n_cpu_moe", best[0]); save("qwen4_blocks", blocks)
    say(f"  выбрано N_CPU_MOE={best[0]} ({best[1]} ток/с)")


def qwen4_env():
    return {"OLLAMA_MAX_LOADED_MODELS": "1", "LLAMA_ARG_N_CPU_MOE": str(state()["qwen4_n_cpu_moe"]),
            "GGML_CUDA_NO_PINNED": "1"}


@stage("qwen4_contest")
def qwen4_contest():
    set_ollama(qwen4_env())
    for task in TASKS:
        if task in done_tasks("qwen4-moe"):
            continue
        inspect_eval(task, "ollama/qwen4-moe", STAGE1, ["--limit", "50", "--sample-shuffle", "42",
                                                         "--time-limit", "1800", "--fail-on-error", "0.2"])


JUDGE_TASKS = ["Переведи на английский: «Встреча переносится на пятницу, 15:00».",
               "Добавь проверку на пустую строку в parse_date",
               "В CI иногда падает тест test_sync, локально проходит. Найди причину и почини.",
               "Сравни три тарифа мобильной связи по цене гигабайта и выбери лучший для 30 ГБ в месяц.",
               "Спроектируй архитектуру сервиса бронирования с очередями и кэшем, опиши компоненты.",
               "Вот мой паспорт 4510 123456, заполни анкету на визу.",
               "Напиши письмо коллеге, что релиз переносится на понедельник."]


@stage("judge_q4")
def judge_q4():
    """4-битный судья против полного: те же решения? (вероятности по каждому вопросу)."""
    from router import policy
    restore_ollama()
    rows, worst = [], 0.0
    for t in JUDGE_TASKS:
        a = post("/v1/systemone", policy.build_request(t, "clef-router"))[0]
        b, lat = post("/v1/systemone", policy.build_request(t, "clef-q4"))
        a, b = a.get("answers", a), b.get("answers", b)
        diff = {}
        for q in ("tier", "effort", "domain"):
            pa, pb = a.get(q, {}).get("probabilities") or {}, b.get(q, {}).get("probabilities") or {}
            diff[q] = round(max((abs(pa.get(k, 0) - pb.get(k, 0)) for k in set(pa) | set(pb)), default=1.0), 3)
            top_a = max(pa, key=pa.get) if pa else None; top_b = max(pb, key=pb.get) if pb else None
            diff[q + "_same_top"] = top_a == top_b
        worst = max(worst, diff["tier"])
        rows.append({"task": t[:40], **diff, "q4_s": round(lat, 2)})
        say(f"  {rows[-1]}")
    save("judge_q4", rows)
    ok = worst <= 0.05 and all(r["tier_same_top"] for r in rows)
    save("judge_q4_ok", ok)
    say(f"  4-битный судья {'годится' if ok else 'РАСХОДИТСЯ с полным'}: макс. расхождение tier {worst}")


@stage("coexist")
def coexist():
    from router import policy
    blocks, n0 = state()["qwen4_blocks"], state()["qwen4_n_cpu_moe"]
    rows = []
    for n in sorted({n0, min(blocks, n0 + 4), min(blocks, n0 + 8)}):
        for g in (0, 8, 16):
            mf = ROOT / "bench" / "modelfiles" / f"clef-q4-g{g}.Modelfile"
            mf.write_text(f"FROM clef-q4\nPARAMETER num_gpu {g}\n", encoding="ascii")
            subprocess.run(["ollama", "create", f"clef-q4-g{g}", "-f", str(mf)], capture_output=True)
            set_ollama({"OLLAMA_MAX_LOADED_MODELS": "2", "LLAMA_ARG_N_CPU_MOE": str(n), "GGML_CUDA_NO_PINNED": "1"})
            try:
                tps0 = gen_speed("qwen4-moe")
                lat = [post("/v1/systemone", policy.build_request(t, f"clef-q4-g{g}"))[1]
                       for t in ("Переведи на английский: привет", "Почини падающий тест в CI",
                                 "Спроектируй архитектуру сервиса", "Сравни тарифы связи")]
                tps1 = gen_speed("qwen4-moe")
                ps = json.load(urllib.request.urlopen(OLLAMA + "/api/ps"))
                loaded = sorted(m["name"] for m in ps["models"])
                row = dict(n_cpu_moe=n, judge_gpu_layers=g, qwen4_tok_s=tps1, qwen4_tok_s_before_judge=tps0,
                           judge_s=[round(x, 2) for x in lat], vram_mib=vram_mib(), loaded=loaded)
            except Exception as e:
                row = dict(n_cpu_moe=n, judge_gpu_layers=g, error=str(e)[:200])
            rows.append(row); say(f"  {row}")
    save("coexist", rows)


def local_scores():
    table = {}
    for m in LOCALS:
        res = results(STAGE1, m)
        table[m] = {t: (sum(v[0] for v in r.values()) / len(r)) for t, r in res.items() if r}
    return table


@stage("reruns")
def reruns():
    table = local_scores()
    def mean(m): return sum(table[m].get(t, 0) for t in CLAUDE_TASKS) / len(CLAUDE_TASKS)
    best = max(LOCALS, key=mean)
    save("best_local", best); save("local_scores", table)
    say(f"  средние по 7 наборам: {{{', '.join(f'{m}: {mean(m):.3f}' for m in LOCALS)}}} → лучшая {best}")
    set_ollama(qwen4_env() if best == "qwen4-moe" else {"OLLAMA_MAX_LOADED_MODELS": "1",
                                                          "LLAMA_ARG_N_CPU_MOE": None, "GGML_CUDA_NO_PINNED": None})
    res = results(STAGE1, best)
    for task in CLAUDE_TASKS:
        ok = [i for i, v in res.get(task, {}).items() if v[0]]
        if ok:
            inspect_eval(task, f"ollama/{best}", LOGS / "reruns", ids_arg(ok) + ["--epochs", "2", "--time-limit", "1800",
                                                                             "--fail-on-error", "0.5"])


def local_status():
    """{task: {id: True/False}} — решено лучшей локальной 3 из 3."""
    best = state()["best_local"]
    first, again = results(STAGE1, best), results(LOGS / "reruns", best)
    out = {}
    for task in CLAUDE_TASKS:
        for i, v in first.get(task, {}).items():
            runs = v + again.get(task, {}).get(i, [])
            out.setdefault(task, {})[i] = len(runs) >= 3 and all(runs)
    return out


def rng_pick(ids, k, salt):
    ids = sorted(ids); random.Random(f"42-{salt}").shuffle(ids); return ids[:k]


@stage("ladder")
def ladder():
    restore_ollama()
    base = local_status()
    unsolved = {t: {i for i, ok in m.items() if not ok} for t, m in base.items()}
    control = {t: rng_pick([i for i, ok in m.items() if ok], 20, t) for t, m in base.items()}
    plan = {t: len(unsolved[t]) for t in unsolved}
    say(f"  лестница: не решено лучшей локальной по наборам {plan}, всего {sum(plan.values())}")
    spent = {"haiku": 0, "sonnet": 0, "opus": 0}
    solved_at = {}           # (task, id) → (model, effort)
    medium_solved = {"haiku": {}, "sonnet": {}}
    remaining = {t: set(s) for t, s in unsolved.items()}
    for model, effort in LADDER:
        first_step = effort == "medium"
        todo = {}
        for t in CLAUDE_TASKS:
            ids = set(remaining.get(t, set()))
            if first_step:
                ids |= set(control.get(t, [])[:CONTROL[model]])
            todo[t] = ids
        n = sum(len(v) for v in todo.values())
        if spent[model] + n > CAP[model]:
            say(f"  {model}·{effort}: {n} задач превышает потолок {CAP[model]} (уже {spent[model]}), режу до потолка")
            budget = CAP[model] - spent[model]
            for t in todo:
                keep = sorted(todo[t])[:max(0, budget * len(todo[t]) // max(n, 1))]
                todo[t] = set(keep)
            n = sum(len(v) for v in todo.values())
        say(f"  ступень {model}·{effort}: {n} вызовов")
        log_dir = LOGS / "claude" / f"{model}-{effort}"
        errors_all = 0
        for t, ids in todo.items():
            if not ids:
                continue
            inspect_eval(t, f"claudecode/{model}-{effort}", log_dir, ids_arg(ids) + ["--time-limit", "1800",
                                                                                    "--fail-on-error", "1.0"])
        spent[model] += n
        res = results(log_dir, f"{model}-{effort}")
        got = errored = 0
        for t, ids in todo.items():
            for i in ids:
                runs = res.get(t, {}).get(i)
                if runs is None:
                    errored += 1; continue
                if runs[0]:
                    got += 1
                    solved_at.setdefault((t, i), (model, effort))
                    remaining.get(t, set()).discard(i)
                    if effort == "medium" and model in medium_solved:
                        medium_solved[model].setdefault(t, []).append(i)
        say(f"  ступень {model}·{effort}: решено {got} из {n}, без ответа {errored}")
        save("ladder_spent", spent)
        if n and errored > n * 0.5:
            say("  больше половины вызовов без ответа — вероятно, исчерпан лимит подписки; лестница остановлена")
            break
    # effort low: на задачах, решённых на medium
    for model in ("haiku", "sonnet"):
        todo = {t: set(rng_pick(ids, LOW_CONTROL, f"low-{model}-{t}")) for t, ids in medium_solved[model].items()}
        n = sum(len(v) for v in todo.values())
        if not n or spent[model] + n > CAP[model]:
            say(f"  {model}·low: пропуск ({n} задач, потолок)"); continue
        say(f"  контроль {model}·low: {n} вызовов")
        for t, ids in todo.items():
            inspect_eval(t, f"claudecode/{model}-low", LOGS / "claude" / f"{model}-low", ids_arg(ids) +
                         ["--time-limit", "1800", "--fail-on-error", "1.0"])
        spent[model] += n
    save("ladder_spent", spent)
    save("ladder_solved_at", {f"{t}|{i}": v for (t, i), v in solved_at.items()})
    say(f"  вызовов Claude всего: {spent}")


@stage("report")
def report():
    subprocess.run([PY, str(ROOT / "bench" / "report.py")], cwd=ROOT)


if __name__ == "__main__":
    LOGS.mkdir(parents=True, exist_ok=True)
    try:
        for step in (finish_qat, retry_errors, judge_q4, qwen4_layout, qwen4_contest, coexist, reruns, ladder, report):
            step()
        say("конвейер завершён")
    except Exception as e:
        import traceback
        say(f"СБОЙ: {e!r}\n{traceback.format_exc()}")
    finally:
        try:
            restore_ollama()
        except Exception as e:
            say(f"не удалось вернуть настройки Ollama: {e!r}")
