"""Сверка судьи с эталоном лестницы (этап 1 плана).

Эталон: 350 задач 7 наборов; ярус = самая дешёвая модель, решившая задачу
(local = gemma4:26b решила 3 из 3; иначе первая ступень Claude, где решено; none — никто).
Судья спрашивается тем же запросом, что в маршрутизаторе (router/policy.build_request),
на отдельном экземпляре Ollama только на процессоре (порт 11435) — видеокарту и основной Ollama не трогает.

  python bench/judge_eval.py run [модель-судьи]   — прогон, ответы в logs/inspect/judge-eval-<модель>.jsonl (продолжает с места)
  python bench/judge_eval.py report [модель]      — точность, пороги, проверка на перемешанных метках
  третий аргумент — вариант критериев: v1 → router/tiers-v1.json, ответы в judge-eval-<модель>-v1.jsonl
"""
import json, os, random, subprocess, sys, time, urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "bench"))
import pipeline as P  # noqa: E402
from router import policy  # noqa: E402

PORT = 11435
URL = f"http://127.0.0.1:{PORT}"
DATA = P.LOGS / "judge-eval-dataset.json"
ORDER = ["local", "glm", "haiku", "sonnet", "opus"]          # по цене
MAXCHARS = 6000                                                # судья с контекстом 4096 токенов


def dataset():
    if DATA.exists():
        return json.loads(DATA.read_text(encoding="utf-8"))
    from inspect_ai.log import list_eval_logs, read_eval_log
    best = P.state()["best_local"]
    base = P.local_status()
    steps = [(m, e) for m, e in P.LADDER]
    cres = {f"{m}-{e}": P.results(P.LOGS / "claude" / f"{m}-{e}", f"{m}-{e}") for m, e in steps}
    texts = {}
    for info in list_eval_logs(str(P.STAGE1), recursive=False):
        h = read_eval_log(info, header_only=True)
        if h.status != "success" or h.eval.model != f"ollama/{best}":
            continue
        log = read_eval_log(info); t = log.eval.task.split("/")[-1]
        for s in log.samples:
            user = [m.text for m in s.messages if m.role == "user"]
            texts[(t, str(s.id))] = user[0] if user else ""
    rows = []
    for t in P.CLAUDE_TASKS:
        for i, ok in base[t].items():
            if ok:
                tier, effort = "local", None
            else:
                hit = next(((m, e) for m, e in steps if cres[f"{m}-{e}"].get(t, {}).get(i, [False])[0]), None)
                tier, effort = (hit if hit else ("none", None))
            rows.append({"task": t, "id": i, "label": tier, "label_effort": effort, "text": texts.get((t, i), "")})
    assert len(rows) == 350 and all(r["text"] for r in rows), (len(rows), sum(1 for r in rows if not r["text"]))
    DATA.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def start_cpu_ollama():
    try:
        urllib.request.urlopen(URL + "/api/version", timeout=2); return None
    except Exception:
        pass
    env = os.environ.copy()
    env.update(OLLAMA_HOST=f"127.0.0.1:{PORT}", CUDA_VISIBLE_DEVICES="-1", GGML_VK_VISIBLE_DEVICES="-1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_KEEP_ALIVE="30m",
               OLLAMA_MODELS=r"E:\AI_Engine\ollama\models")
    log = open(P.LOGS / "judge-eval-ollama.log", "w", encoding="utf-8")
    proc = subprocess.Popen([r"C:\Users\User3\AppData\Local\Programs\Ollama\ollama.exe", "serve"], env=env,
                            stdout=log, stderr=log, creationflags=0x08000000)
    for _ in range(60):
        try:
            urllib.request.urlopen(URL + "/api/version", timeout=2); return proc
        except Exception:
            time.sleep(1)
    raise RuntimeError("CPU-экземпляр Ollama не поднялся")


def tiers_for(variant):
    return policy.load_tiers(ROOT / "router" / (f"tiers-{variant}.json" if variant else "tiers.json"))


def out_path(model, variant):
    return P.LOGS / f"judge-eval-{model.replace(':', '_')}{'-' + variant if variant else ''}.jsonl"


def ask(text, model, tiers=None):
    body = json.dumps(policy.build_request(text[:MAXCHARS], model, tiers), ensure_ascii=False).encode()
    req = urllib.request.Request(URL + "/v1/systemone", data=body, headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r), time.time() - t


def run(model, variant=None):
    rows = dataset()
    tiers = tiers_for(variant)
    out = out_path(model, variant)
    done = set()
    if out.exists():
        done = {(j["task"], j["id"]) for j in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    proc = start_cpu_ollama()
    try:
        with out.open("a", encoding="utf-8") as f:
            for n, r in enumerate(rows):
                if (r["task"], r["id"]) in done:
                    continue
                try:
                    resp, sec = ask(r["text"], model, tiers)
                    rec = {"task": r["task"], "id": r["id"], "answers": resp.get("answers", resp), "seconds": round(sec, 2)}
                except Exception as e:
                    rec = {"task": r["task"], "id": r["id"], "error": repr(e)[:300]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                if n % 25 == 0:
                    print(time.strftime("%H:%M"), n, rec.get("seconds", rec.get("error")), flush=True)
    finally:
        if proc:
            proc.terminate()


def report(model, variant=None):
    rows = {(r["task"], r["id"]): r for r in dataset()}
    res = [json.loads(l) for l in out_path(model, variant).read_text(encoding="utf-8").splitlines()]
    tiers = tiers_for(variant)
    print("критерии:", tiers["version"])
    recs, errors = [], 0
    for j in res:
        if "error" in j:
            errors += 1; continue
        try:
            tier, probs, conf = policy._choice(j["answers"], "tier", tiers["tier"])
            p_priv = policy._noul(j["answers"], "private")
        except ValueError:
            errors += 1; continue
        recs.append({**rows[(j["task"], j["id"])], "pred": tier, "conf": conf, "probs": probs, "p_private": p_priv,
                     "sec": j["seconds"]})
    print(f"судья {model}: ответов {len(recs)}, сбоев {errors}, среднее время {sum(r['sec'] for r in recs)/len(recs):.1f} с")
    print("метки эталона:", dict(Counter(r["label"] for r in recs)))
    print("выбор судьи:  ", dict(Counter(r["pred"] for r in recs)))
    lab = [r for r in recs if r["label"] != "none"]

    def score(items, labels):
        exact = under = over = glm = 0
        for r, l in zip(items, labels):
            glm += r["pred"] == "glm"          # GLM не замерялся: считаем его ступенью между local и haiku
            d = ORDER.index(r["pred"]) - ORDER.index(l)
            exact += d == 0; under += d < 0; over += d > 0
        return exact, under, over, glm
    print("\nматрица (строка — эталон, столбец — судья):")
    print("        " + "".join(f"{c:>8}" for c in ORDER))
    for l in ORDER + ["none"]:
        c = Counter(r["pred"] for r in recs if r["label"] == l)
        if sum(c.values()):
            print(f"{l:>8}" + "".join(f"{c[x]:>8}" for x in ORDER))
    e, u, o, g = score(lab, [r["label"] for r in lab])
    n = len(lab)
    print(f"\nвсе ответы (без порога), задач с меткой {n}: точно {e} ({100*e/n:.0f}%), ниже нужного {u} ({100*u/n:.0f}%), "
          f"выше нужного {o} ({100*o/n:.0f}%), glm {g}")
    rnd = random.Random(7); shuffled = [r["label"] for r in lab]; rnd.shuffle(shuffled)
    es, us, os_, gs = score(lab, shuffled)
    print(f"проверка: те же ответы против ПЕРЕМЕШАННЫХ меток: точно {es} ({100*es/n:.0f}%)")
    cnt = Counter(r["label"] for r in lab); top = cnt.most_common(1)[0]
    print(f"база «всегда {top[0]}»: точно {top[1]} ({100*top[1]/n:.0f}%), ниже нужного {n-top[1]}")
    print("\nпорог уверенности: доля сразу отправленных / вопросов пользователю / среди отправленных: точно, ниже, выше")
    for th in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        routed = [r for r in lab if r["conf"] is not None and r["conf"] >= th]
        e2, u2, o2, g2 = score(routed, [r["label"] for r in routed])
        k = len(routed)
        print(f"  {th:.2f}: отправлено {k} ({100*k/n:.0f}%), вопросов {n-k} ({100*(n-k)/n:.0f}%); "
              + (f"точно {e2}, ниже {u2}, выше {o2}, glm {g2}" if k else "—"))
    print(f"\nprivate > 0.5 (уйдёт на local без вопросов): {sum(r['p_private'] > 0.5 for r in recs)} задач")
    by = Counter((r["task"], r["pred"]) for r in recs)
    print("\nвыбор судьи по наборам:")
    for t in P.CLAUDE_TASKS:
        print(f"  {t:>14}: " + ", ".join(f"{p} {by[(t, p)]}" for p in ORDER if by[(t, p)]))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    model = sys.argv[2] if len(sys.argv) > 2 else "clef-q4"
    variant = sys.argv[3] if len(sys.argv) > 3 else None
    (run if cmd == "run" else report)(model, variant)
