"""Замер Ollama: скорость генерации и цена смены моделей (судья ↔ исполнитель)."""
import json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import policy

OLLAMA = "http://127.0.0.1:11434"
PROMPT = "Напиши на Python функцию, которая проверяет, является ли строка палиндромом, и три теста к ней."

def post(path, body, timeout=600):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=timeout)); return r, time.time() - t

def generate(model):
    r, wall = post("/api/generate", {"model": model, "prompt": PROMPT, "stream": False, "think": False,
                                      "options": {"num_predict": 300}})
    tps = r["eval_count"] / (r["eval_duration"] / 1e9)
    return {"model": model, "wall_s": round(wall, 2), "load_s": round(r.get("load_duration", 0) / 1e9, 2),
            "gen_tok_s": round(tps, 1), "prompt_tok_s": round(r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1) / 1e9, 1e-9), 1)}

def judge(model):
    _, wall = post("/v1/systemone", policy.build_request("Добавь проверку на пустую строку в parse_date", model))
    return {"judge": model, "wall_s": round(wall, 2)}

if __name__ == "__main__":
    judge_model, main_model = sys.argv[1], sys.argv[2]
    steps = [("judge", judge_model), ("main", main_model), ("judge", judge_model), ("main", main_model), ("main", main_model)]
    for kind, m in steps:
        print(json.dumps(judge(m) if kind == "judge" else generate(m), ensure_ascii=False), flush=True)
    ps = json.load(urllib.request.urlopen(OLLAMA + "/api/ps"))
    print("loaded:", [(x["name"], round(x["size_vram"] / 2**30, 1), round(x["size"] / 2**30, 1)) for x in ps["models"]])
