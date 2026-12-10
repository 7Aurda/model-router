"""OpenAI-совместимый маршрутизатор на хосте: модель "auto" → судья → исполнитель.

Запуск: python -m router.server   (из корня model-router; порт 4000)
Исполнители:
  local  — Ollama /v1/chat/completions (запрос пересылается как есть, вместе с tools);
  glm    — OpenAI-совместимый API GLM (GLM_BASE_URL, GLM_API_KEY, GLM_MODEL в .env);
  haiku/sonnet/opus — мост в Claude Code (router/claude_bridge.py), по подписке.
Каскад: задача начинается на local (или на ярусе уверенной подсказки судьи, policy.decide).
Ответ пользователя одним словом «выше» отправляет ту же задачу на следующую ступень
tiers["cascade"] (local → glm при ключе → haiku·medium → … → opus·max); неудачный ответ и само
«выше» вычищаются из истории до исполнителя и до судьи. Ступень предыдущего ответа читается
из его заголовка («→ Claude Code · Haiku · effort medium», «→ GLM»); без заголовка — local.
Вопрос пользователю (ASK_MARK) остаётся для случаев, когда ярус исполнить нельзя (нет ключа GLM,
нет каталога для Claude); ответ одним словом-ярусом отправляет задачу туда.
"""
import hashlib
import json
import os
import queue
import re
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import claude_bridge, policy

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "decisions.jsonl"
OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "clef-router")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "gemma4:26b")
TIERS = policy.load_tiers()
# Единственный признак вопроса маршрутизатора — им заканчивается каждое такое сообщение.
ASK_MARK = "[router] Куда отправить?"
LEASE_TTL_S = 1800  # догадка: агентский цикл одной реплики короче получаса
LEASES = {}
LEASE_LOCK = threading.Lock()
KEEPALIVE_S = 10
ESCALATE_WORDS = {"выше", "up"}
HEADER_RE = re.compile(r"^→ (?:Claude Code · (\w+) · effort (\w+)|(GLM))", re.M)


def load_env(path=ROOT / ".env"):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def log(record):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record},
                             ensure_ascii=False) + "\n")


def text_of(message):
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def is_tier_word(text):
    return text.strip().lower().rstrip(".!") in TIERS["ladder"]


def is_escalation(message):
    return message.get("role") == "user" and text_of(message).strip().lower().rstrip(".!") in ESCALATE_WORDS


def escalation_from(messages):
    """Если последняя реплика — «выше»: ступень (tier, effort), на которой был дан отвергнутый ответ."""
    if not messages or not is_escalation(messages[-1]):
        return None
    tail = []
    for message in reversed(messages[:-1]):
        if message.get("role") == "user":
            break
        tail.append(message)
    for message in tail:  # с конца: последний ответ хода
        match = HEADER_RE.search(text_of(message)) if message.get("role") == "assistant" else None
        if match:
            return ("glm", None) if match.group(3) else (match.group(1).lower(), match.group(2).lower())
    return ("local", None)


def next_step(current, cascade=None):
    """Следующая ступень каскада после current; glm без ключа пропускается; None — выше некуда."""
    steps = [tuple(s) for s in (cascade or TIERS["cascade"])
             if s[0] != "glm" or os.environ.get("GLM_API_KEY")]
    order = [tuple(s) for s in (cascade or TIERS["cascade"])]
    if current in order:
        rank = order.index(current)
    else:  # ступень вне списка (например sonnet·low) — после последней ступени того же яруса ниже её
        same = [i for i, s in enumerate(order) if s[0] == current[0]]
        rank = same[0] - 1 if same else -1
    later = [s for s in steps if order.index(s) > rank]
    return later[0] if later else None


def strip_router_turns(messages):
    """Убирает наши вопросы и ответы-ярусы на них, а также отвергнутые ответы со словом «выше»:
    исполнитель и судья видят только работу."""
    clean, skip_answer = [], False
    for message in messages:
        role = message.get("role")
        if is_escalation(message):
            while clean and clean[-1].get("role") != "user":
                clean.pop()
            skip_answer = False
            continue
        if role == "assistant" and ASK_MARK in text_of(message):
            skip_answer = True
            continue
        if skip_answer and role == "user" and is_tier_word(text_of(message)):
            skip_answer = False
            continue
        skip_answer = False
        clean.append(message)
    return clean


def pending_choice(messages):
    """Ярус, который пользователь только что назвал в ответ на наш вопрос, или None."""
    if len(messages) < 2 or messages[-1].get("role") != "user":
        return None
    answer, asked = text_of(messages[-1]), text_of(messages[-2])
    if messages[-2].get("role") == "assistant" and ASK_MARK in asked and is_tier_word(answer):
        return answer.strip().lower().rstrip(".!")
    return None


def ask_message(explanation, options):
    return f"{explanation.replace('Куда отправить?', '').strip()}\nВарианты: {', '.join(options)}\n{ASK_MARK}"


def user_turns(messages):
    return [text_of(m) for m in messages if m.get("role") == "user"]


def workdir_from_system(messages):
    """OpenCode пишет каталог в системный промпт (<env> Working directory: …) — замер пробой 08.12.2026."""
    for message in messages:
        if message.get("role") == "system":
            match = re.search(r"^\s*Working directory:\s*(.+?)\s*$", text_of(message), re.M)
            if match and os.path.isdir(match.group(1)):
                return match.group(1)
    return None


def conversation_id(messages, cwd):
    """Стабильный id разговора: каталог + системный промпт + первая реплика пользователя."""
    system = next((text_of(m) for m in messages if m.get("role") == "system"), "")
    first = next((text_of(m) for m in messages if m.get("role") == "user"), "")
    return hashlib.sha256(f"{cwd}\x00{system}\x00{first}".encode("utf-8")).hexdigest()[:16]


def lease_get(key):
    with LEASE_LOCK:
        now = time.time()
        for stale in [k for k, (ts, _) in LEASES.items() if now - ts > LEASE_TTL_S]:
            del LEASES[stale]
        entry = LEASES.get(key)
        return entry[1] if entry else None


def lease_put(key, decision):
    with LEASE_LOCK:
        LEASES[key] = (time.time(), decision)


def post_json(url, body, headers=None, timeout=600):
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as stream:
        return json.load(stream)


def run_openai(base_url, model, body, api_key=None):
    payload = {**body, "model": model, "stream": False}
    payload.pop("stream_options", None)
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    return post_json(base_url.rstrip("/") + "/chat/completions", payload, headers)


def completion(text, model):
    return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}]}


def history_text(messages, limit=6000):
    """Прежние ходы разговора текстом — для судьи и для Claude, пришедшего на середину."""
    lines = [f"{m.get('role')}: {text_of(m)}" for m in messages[:-1]
             if m.get("role") in ("user", "assistant") and text_of(m)]
    return "\n".join(lines)[-limit:]


def execute(tier, effort, body, messages, conv_id, workdir):
    if tier == "local":
        return run_openai(OLLAMA + "/v1", LOCAL_MODEL, body)
    if tier == "glm":
        if not os.environ.get("GLM_API_KEY"):
            options = [t for t in TIERS["ladder"] if t != "glm"]
            return completion(ask_message("Ярус GLM выбран, но ключ GLM не настроен (GLM_API_KEY в .env).",
                                          options), "router")
        result = run_openai(os.environ["GLM_BASE_URL"], os.environ["GLM_MODEL"], body,
                            os.environ["GLM_API_KEY"])
        message = result["choices"][0].get("message") or {}
        if isinstance(message.get("content"), str) and message["content"]:
            message["content"] = "→ GLM\n\n" + message["content"]  # по заголовку «выше» знает ступень
        return result
    if not workdir:
        options = ["local", "glm"]
        return completion(ask_message(
            f"Ярус {tier} — это Claude Code, а каталог проекта не передан (заголовок X-Workdir в "
            "opencode.json проекта). Без него Claude Code работал бы не в той папке.", options), "router")
    result = claude_bridge.run(user_turns(messages)[-1], tier, effort, conv_id, workdir,
                               history=history_text(messages))
    header = f"→ Claude Code · {tier.capitalize()} · effort {effort}\n\n"
    return completion(header + result["text"], f"claude-{tier}")


def route(body, workdir, session=None):
    raw = body.get("messages") or []
    requested = (body.get("model") or "auto").split("/")[-1]
    chosen = pending_choice(raw)
    escalated = escalation_from(raw)
    messages = strip_router_turns(raw)
    body = {**body, "messages": messages}
    turns = user_turns(messages)
    task = turns[-1] if turns else ""
    conv_id = ("oc-" + session) if session else conversation_id(messages, workdir or "")
    lease_key = f"{conv_id}|{len(turns)}"
    effort = "medium"
    if chosen:
        decision = {"action": "route", "tier": chosen, "effort": effort, "reason": "user_choice"}
        lease_put(lease_key, decision)
    elif escalated:
        step = next_step(escalated)
        log({"conv": conv_id, "task_head": task[:200], "reason": "escalation", "from": list(escalated),
             "to": list(step) if step else None})
        if step is None:
            return completion("Выше некуда: ответ уже дала верхняя ступень (Opus · effort max). "
                              "Уточните задачу или разбейте её на части.", "router")
        decision = {"action": "route", "tier": step[0], "effort": step[1] or "medium",
                    "reason": "escalation", "from": list(escalated)}
        lease_put(lease_key, decision)
    elif requested.replace("claude-", "") in TIERS["ladder"]:
        decision = {"action": "route", "tier": requested.replace("claude-", ""), "reason": "explicit_model"}
    else:
        # Липкость маршрута (lease "user_turn" у jev): шаги агента с инструментами внутри одной
        # реплики пользователя идут на тот же ярус; судья спрашивается раз на реплику.
        decision = lease_get(lease_key)
        if decision is None:
            decision = policy.ask_judge(task, OLLAMA + "/v1/systemone", JUDGE_MODEL, TIERS,
                                        history=history_text(messages))
            if decision["action"] == "route":
                lease_put(lease_key, decision)
    tier, effort = decision.get("tier"), decision.get("effort") or "medium"
    log({"conv": conv_id, "task_head": task[:200], "requested": requested, **decision})
    if decision["action"] == "ask":
        return completion(ask_message(decision["explanation"], decision.get("options") or TIERS["ladder"]),
                          "router")
    return execute(tier, effort, body, messages, conv_id, workdir)


def safe_route(body, workdir, session=None):
    try:
        return route(body, workdir, session)
    except Exception as error:  # исполнитель упал — говорим об этом, а не молчим
        log({"error": repr(error)})
        return completion(ask_message(f"Исполнитель вернул ошибку: {error!r}.", TIERS["ladder"]), "router")


def to_chunks(payload):
    """Готовый ответ → поток OpenAI: роль+текст, вызовы инструментов с index, затем finish_reason.
    В потоке у каждого tool_call обязателен index — без него клиент не соберёт вызов."""
    choice = payload["choices"][0]
    message = choice.get("message") or {}
    base = {k: payload[k] for k in ("id", "created", "model") if k in payload}
    base["object"] = "chat.completion.chunk"
    delta = {"role": "assistant", "content": message.get("content") or ""}
    chunks = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}]
    calls = message.get("tool_calls") or []
    if calls:
        indexed = [{"index": i, "id": c.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function", "function": c.get("function", {})}
                   for i, c in enumerate(calls)]
        chunks.append({**base, "choices": [{"index": 0, "delta": {"tool_calls": indexed},
                                            "finish_reason": None}]})
    finish = choice.get("finish_reason") or ("tool_calls" if calls else "stop")
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    return chunks


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, code, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, body, workdir, session=None):
        """Заголовки сразу, пока работа идёт — SSE-комментарии раз в KEEPALIVE_S, чтобы клиент не оборвал."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        box = queue.Queue()
        threading.Thread(target=lambda: box.put(safe_route(body, workdir, session)), daemon=True).start()
        while True:
            try:
                payload = box.get(timeout=KEEPALIVE_S)
                break
            except queue.Empty:
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        for chunk in to_chunks(payload):
            self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            names = ["auto", "local", "glm", "claude-haiku", "claude-sonnet", "claude-opus"]
            self._json(200, {"object": "list", "data": [{"id": n, "object": "model"} for n in names]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        workdir = (self.headers.get("X-Workdir") or workdir_from_system(body.get("messages") or [])
                   or os.environ.get("ROUTER_WORKDIR") or None)
        session = self.headers.get("x-opencode-session-id")
        if body.get("stream"):
            return self._stream(body, workdir, session)
        self._json(200, safe_route(body, workdir, session))


def main():
    global OLLAMA, JUDGE_MODEL, LOCAL_MODEL
    load_env()  # .env читается до того, как берутся настройки, — иначе действуют значения по умолчанию
    OLLAMA = os.environ.get("OLLAMA_BASE_URL", OLLAMA)
    JUDGE_MODEL = os.environ.get("JUDGE_MODEL", JUDGE_MODEL)
    LOCAL_MODEL = os.environ.get("LOCAL_MODEL", LOCAL_MODEL)
    port = int(os.environ.get("ROUTER_PORT", "4000"))
    print(f"router on http://127.0.0.1:{port}/v1  judge={JUDGE_MODEL} local={LOCAL_MODEL}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
