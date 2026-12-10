"""Судья рядом с исполнителем: задержка судьи, не выгружается ли исполнитель, и те же ли решения."""
import json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import policy

OLLAMA = "http://127.0.0.1:11434"
TASKS = ["Переведи на английский: «Встреча переносится на пятницу, 15:00».",
         "Добавь проверку на пустую строку в parse_date",
         "В CI иногда падает тест test_sync, локально проходит. Найди причину и почини.",
         "Сравни три тарифа мобильной связи по цене гигабайта и выбери лучший для 30 ГБ в месяц.",
         "Спроектируй архитектуру сервиса бронирования с очередями и кэшем, опиши компоненты."]

def post(path, body):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=600)); return r, time.time() - t

def main_gen(model):
    r, wall = post("/api/generate", {"model": model, "prompt": "Скажи «готово».", "stream": False, "think": False,
                                      "options": {"num_predict": 200}})
    return {"main": model, "wall_s": round(wall, 2), "load_s": round(r.get("load_duration", 0) / 1e9, 2),
            "gen_tok_s": round(r["eval_count"] / (r["eval_duration"] / 1e9), 1)}

def top(ans, key):
    a = ans.get(key, {}); p = a.get("probabilities") or {}
    return sorted(p.items(), key=lambda kv: -kv[1])[:2]

if __name__ == "__main__":
    judge, main = sys.argv[1], sys.argv[2]
    print(json.dumps(main_gen(main), ensure_ascii=False), flush=True)
    for i, t in enumerate(TASKS):
        r, wall = post("/v1/systemone", policy.build_request(t, judge))
        ans = r.get("answers", r)
        print(json.dumps({"task": i, "wall_s": round(wall, 2), "tier": top(ans, "tier")}, ensure_ascii=False), flush=True)
    print(json.dumps(main_gen(main), ensure_ascii=False))
    ps = json.load(urllib.request.urlopen(OLLAMA + "/api/ps"))
    print("loaded:", [(x["name"], round(x["size_vram"] / 2**30, 1), round(x["size"] / 2**30, 1)) for x in ps["models"]])
