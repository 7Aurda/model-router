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
import random
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import claude_bridge, policy

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "decisions.jsonl"
SHADOW_LOG = ROOT / "logs" / "shadow.jsonl"
SHADOW_LOCK = threading.Lock()
SHADOW_COUNT = {}  # дата → число теневых вызовов (начальное значение — из SHADOW_LOG)
OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "clef-q4-g16")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "qwen4-35b-a3b-ud-iq4_xs")
# Свой OpenAI-совместимый адрес локальной модели (например STRATA); пусто — Ollama.
LOCAL_BASE_URL = os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8090/v1")  # STRATA; пусто — Ollama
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


def run_openai_stream(base_url, model, body, api_key, emit):
    """Поток исполнителя: каждое событие сразу уходит в emit (клиенту), а итоговый ответ собирается для тени и
    журнала. Без этого клиент получал готовый ответ разом и считал скорость по 0,1 мс потока (случай 18.12)."""
    payload = {**body, "model": model, "stream": True, "stream_options": {"include_usage": True}}
    headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + api_key} if api_key else {})}
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", method="POST", headers=headers,
                                     data=json.dumps(payload).encode("utf-8"))
    content, calls, finish, usage, head = [], {}, None, None, {}
    with urllib.request.urlopen(request, timeout=600) as stream:
        for raw in stream:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            for choice in event.get("choices") or []:  # клиенту нужен index и id у вызова (как в to_chunks)
                for i, part in enumerate((choice.get("delta") or {}).get("tool_calls") or []):
                    part.setdefault("index", i)
                    if part["index"] not in calls:
                        part["id"] = part.get("id") or f"call_{uuid.uuid4().hex[:12]}"
            emit(event)
            head = head or {k: event[k] for k in ("id", "created", "model") if k in event}
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    content.append(delta["content"])
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part["index"], {"id": None, "type": "function",
                                                            "function": {"name": "", "arguments": ""}})
                    call["id"] = part.get("id") or call["id"]
                    function = part.get("function") or {}
                    call["function"]["name"] += function.get("name") or ""
                    call["function"]["arguments"] += function.get("arguments") or ""
                finish = choice.get("finish_reason") or finish
    if finish is None:  # соединение кончилось без finish_reason — ответ неполный
        raise ConnectionError("поток исполнителя оборвался до конца ответа")
    message = {"role": "assistant", "content": "".join(content)}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {**head, "object": "chat.completion", "streamed": True, "usage": usage,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}]}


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


def execute(tier, effort, body, messages, conv_id, workdir, emit=None):
    if tier == "local":
        args = (LOCAL_BASE_URL or OLLAMA + "/v1", LOCAL_MODEL, body, os.environ.get("LOCAL_API_KEY") or None)
        return run_openai_stream(*args, emit) if emit else run_openai(*args)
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


# ---------- Личные данные и «выше» ----------
# Решение пользователя 14.12.2026: если у задачи признак личных данных и «выше» ведёт её из local/GLM в Claude,
# маршрутизатор сначала спрашивает. «да» — подъём; «нет» — задача остаётся, в Claude ничего не уходит.
PRIVATE_TAG = "[router·личное]"
CLAUDE_TIERS = {"haiku", "sonnet", "opus"}


def is_private(decision):
    return bool(decision) and (decision.get("reason") == "private"
                               or (decision.get("p_private") or 0) > policy.PRIVATE_THRESHOLD)


def privacy_unknown(decision):
    """Судья не ответил или признак не разобран: есть ли личные данные, никто не проверял."""
    return not decision or decision.get("p_private") is None


def is_private_question(message):
    return message.get("role") == "assistant" and text_of(message).startswith(PRIVATE_TAG)


def private_reply(messages):
    if len(messages) >= 2 and messages[-1].get("role") == "user" and is_private_question(messages[-2]):
        word = _word(messages[-1])
        return "yes" if word in SHADOW_YES else "no" if word in SHADOW_NO else None
    return None


def clean_private(messages):
    """Вопрос, ответ «да»/«нет» и наше подтверждение исполнителю не нужны. После «нет» убирается и «выше» —
    отвергнутый ответ тогда остаётся в разговоре: подъёма не было."""
    clean = []
    for i, message in enumerate(messages):
        if is_private_question(message):
            continue
        if message.get("role") == "user" and i and is_private_question(messages[i - 1]):
            word = _word(message)
            if word in SHADOW_NO and clean and is_escalation(clean[-1]):
                clean.pop()
            if word in SHADOW_YES | SHADOW_NO:
                continue
        clean.append(message)
    return clean


def route(body, workdir, session=None, emit=None):
    """emit — куда слать события потока исполнителя (только local и только для потокового запроса клиента)."""
    raw = body.get("messages") or []
    requested = (body.get("model") or "auto").split("/")[-1]
    reply = shadow_reply(raw)
    raw = clean_shadow(raw)
    private_answer = private_reply(raw)
    if private_answer == "no":
        return completion(PRIVATE_TAG + " Хорошо, в Claude не отправляю. "
                          "Прошлый ответ остаётся; уточните задачу или выберите модель вручную.", "router")
    raw = clean_private(raw)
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
        before = lease_get(lease_key)
        if privacy_unknown(before) and escalated[0] not in CLAUDE_TIERS:  # лист истёк или без признака — заново
            before = policy.ask_judge(task, OLLAMA + "/v1/systemone", JUDGE_MODEL, TIERS,
                                      history=history_text(messages))
        unknown = privacy_unknown(before)
        if ((is_private(before) or unknown) and escalated[0] not in CLAUDE_TIERS and step[0] in CLAUDE_TIERS
                and private_answer != "yes"):
            why = ("Судья не ответил, признак личных данных не проверен" if unknown
                   else "В задаче признак личных данных")
            return completion(f"{PRIVATE_TAG} {why}, а следующая ступень — Claude "
                              f"{step[0].capitalize()}. Отправить её туда? Ответьте «да» или «нет».", "router")
        decision = {"action": "route", "tier": step[0], "effort": step[1] or "medium",
                    "reason": "escalation", "from": list(escalated)}
        if not privacy_unknown(before):  # признак идёт со ступенью дальше — для следующего «выше», журнала и тени
            decision["p_private"] = before["p_private"]
        lease_put(lease_key, decision)
    elif requested.replace("claude-", "") in TIERS["ladder"]:
        decision = {"action": "route", "tier": requested.replace("claude-", ""), "reason": "explicit_model"}
    else:
        # Липкость маршрута (lease "user_turn" у jev): шаги агента с инструментами внутри одной
        # реплики пользователя идут на тот же ярус; судья спрашивается раз на реплику.
        decision = lease_get(lease_key)
        if decision is None:
            started = time.time()
            decision = policy.ask_judge(task, OLLAMA + "/v1/systemone", JUDGE_MODEL, TIERS,
                                        history=history_text(messages))
            judge_s = round(time.time() - started, 2)
            if shadow_should_ask(decision, requested, messages):
                decision = {**decision, "shadow": "pending", "shadow_task": task,
                            "shadow_history": history_text(messages)}
                lease_put(lease_key, decision)
                log({"conv": conv_id, "task_head": task[:200], "requested": requested, "judge_s": judge_s,
                     **{k: v for k, v in decision.items() if k not in ("shadow_task", "shadow_history")}})
                return completion(shadow_question(), "router")
            if decision["action"] == "route":
                lease_put(lease_key, decision)
            decision = {**decision, "judge_s": judge_s}
        elif decision.get("shadow") == "pending":
            decision = {**decision, "shadow": reply == "yes"}
            lease_put(lease_key, decision)
    tier, effort = decision.get("tier"), decision.get("effort") or "medium"
    log({"conv": conv_id, "task_head": task[:200], "requested": requested,
         **{k: v for k, v in decision.items() if k not in ("shadow_task", "shadow_history")}})
    if decision["action"] == "ask":
        return completion(ask_message(decision["explanation"], decision.get("options") or TIERS["ladder"]),
                          "router")
    result = execute(tier, effort, body, messages, conv_id, workdir, emit)
    return shadow_after(decision, lease_key, messages, result, conv_id)


# ---------- Теневой режим ----------
# Раз в SHADOW_EVERY задач, которые судья оставил на local, маршрутизатор до запуска спрашивает пользователя,
# включить ли на этой задаче тень. «да» — local отвечает как обычно, а та же задача в фоне уходит в SHADOW_TIER;
# пара ложится в logs/shadow.jsonl, разбор — bench/shadow_review.py. Любой другой ответ — без тени.
# Настройки (.env): SHADOW_EVERY (0 — не спрашивать), SHADOW_TIER (sonnet), SHADOW_EFFORT (medium),
# SHADOW_DAILY_LIMIT — потолок теневых вызовов Claude в сутки (20).
SHADOW_TAG = "[router·тень]"
SHADOW_YES = {"да", "yes", "ага", "давай"}
SHADOW_NO = {"нет", "no", "не надо"}
SKIP_SHADOW_REASONS = {"private", "user_choice", "escalation", "explicit_model"}
SHADOW_SEEN = [0]  # задач, подходящих для тени, с запуска сервера


def shadow_settings():
    return {"every": int(os.environ.get("SHADOW_EVERY") or 0),
            "tier": os.environ.get("SHADOW_TIER") or "sonnet",
            "effort": os.environ.get("SHADOW_EFFORT") or "medium",
            "daily": int(os.environ.get("SHADOW_DAILY_LIMIT") or 20)}


def shadow_used_today(today):
    with SHADOW_LOCK:
        if today not in SHADOW_COUNT:
            try:
                lines = SHADOW_LOG.read_text(encoding="utf-8").splitlines()
            except OSError:
                lines = []
            SHADOW_COUNT[today] = sum(1 for line in lines if line.startswith('{"date": "' + today))
        return SHADOW_COUNT[today]


def shadow_reserve(limit, today):
    """Занять место в суточном потолке; False — потолок исчерпан."""
    shadow_used_today(today)
    with SHADOW_LOCK:
        if SHADOW_COUNT[today] >= limit:
            return False
        SHADOW_COUNT[today] += 1
        return True


def _word(message):
    return text_of(message).strip().lower().strip(".!")


def is_shadow_question(message):
    return message.get("role") == "assistant" and text_of(message).startswith(SHADOW_TAG)


def shadow_reply(messages):
    """«yes»/«no» — пользователь только что ответил на вопрос о тени; None — нет такого ответа."""
    if len(messages) >= 2 and messages[-1].get("role") == "user" and is_shadow_question(messages[-2]):
        word = _word(messages[-1])
        return "yes" if word in SHADOW_YES else "no" if word in SHADOW_NO else None
    return None


def clean_shadow(messages):
    """Исполнитель и судья не видят теневой режим: ни вопроса, ни ответа «да»/«нет» на него.
    Ответ другими словами остаётся — это новая реплика пользователя (тень на прошлой задаче не включается)."""
    clean = []
    for i, message in enumerate(messages):
        if is_shadow_question(message):
            continue
        if message.get("role") == "user" and i and is_shadow_question(messages[i - 1]) \
                and _word(message) in SHADOW_YES | SHADOW_NO:
            continue
        clean.append(message)
    return clean


def shadow_eligible(decision, requested, messages):
    """Тень — для обычной реплики, которую судья оставил на local. Не для личных данных (они не уходят в
    Claude), не для выбора модели вручную или словом «выше», не для шагов инструментов."""
    if decision.get("action") != "route" or decision.get("tier") != "local" or requested != "auto":
        return False
    if decision.get("reason") in SKIP_SHADOW_REASONS:
        return False
    if (decision.get("p_private") or 0) > policy.PRIVATE_THRESHOLD:
        return False
    return bool(messages) and messages[-1].get("role") == "user"


def shadow_should_ask(decision, requested, messages):
    settings = shadow_settings()
    if settings["every"] <= 0 or not shadow_eligible(decision, requested, messages):
        return False
    with SHADOW_LOCK:
        SHADOW_SEEN[0] += 1
        due = SHADOW_SEEN[0] % settings["every"] == 0
    return due and shadow_used_today(time.strftime("%Y-%m-%d")) < settings["daily"]


def shadow_question():
    tier = shadow_settings()["tier"]
    return (f"{SHADOW_TAG} Задача пойдёт на локальную модель. Включить на ней теневой режим? "
            f"Тогда та же задача в фоне уйдёт ещё и в {tier}, ответы сравним потом; вы увидите только ответ "
            "локальной. Ответьте «да» или «нет».")


WORK_ITEM_LIMIT = 20000   # знаков на один результат инструмента — догадка
WORK_TOTAL_LIMIT = 150000  # знаков на весь ход работы — догадка, чтобы запрос к Claude не раздувался


def work_transcript(messages):
    """Ход работы local по текущей задаче: вызовы инструментов и их результаты после последней реплики
    пользователя — тени это даётся текстом, чтобы она знала то же, что прочитала local."""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    parts = []
    for message in messages[last_user + 1:]:
        if message.get("role") == "assistant":
            if text_of(message).strip():
                parts.append("Пояснение local: " + text_of(message).strip())
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                parts.append(f"→ вызов {fn.get('name', '?')}({fn.get('arguments', '')})")
        elif message.get("role") == "tool":
            body = text_of(message)
            if len(body) > WORK_ITEM_LIMIT:
                body = body[:WORK_ITEM_LIMIT] + f"\n…[обрезано: ещё {len(body) - WORK_ITEM_LIMIT} знаков]"
            parts.append("← результат:\n" + body)
    work = "\n\n".join(parts)
    if len(work) > WORK_TOTAL_LIMIT:
        work = work[:WORK_TOTAL_LIMIT] + "\n…[ход работы обрезан]"
    return work


def shadow_after(decision, lease_key, messages, result, conv_id):
    """Согласие было — когда local дал текстовый ответ (конец задачи), тень запускается один раз."""
    if decision.get("shadow") is not True or decision.get("shadow_done") or decision.get("tier") != "local":
        return result
    message = ((result or {}).get("choices") or [{}])[0].get("message") or {}
    if not (isinstance(message.get("content"), str) and message["content"].strip()) or message.get("tool_calls"):
        return result  # шаг инструментов — ждём итогового ответа
    lease_put(lease_key, {**decision, "shadow_done": True})
    settings = shadow_settings()
    if not shadow_reserve(settings["daily"], time.strftime("%Y-%m-%d")):
        return result
    turns = user_turns(messages)
    asked = [m for m in messages if m.get("role") in ("user", "assistant")]
    spawn(run_shadow, {
        "date": time.strftime("%Y-%m-%d"), "time": time.strftime("%H:%M:%S"), "conv": conv_id,
        "task": decision.get("shadow_task") or (turns[-1] if turns else ""),
        "history": decision.get("shadow_history", history_text(asked)),
        "work": work_transcript(messages),
        "local_model": LOCAL_MODEL, "local": message["content"],
        "shadow_tier": settings["tier"], "shadow_effort": settings["effort"],
        "judge": {k: decision.get(k) for k in ("reason", "domain", "p_private")}})
    return result


def spawn(fn, *args):
    threading.Thread(target=fn, args=args, daemon=True).start()


def run_shadow(record):
    started = time.time()
    try:
        record["shadow"] = claude_bridge.shadow(record["task"], record["shadow_tier"], record["shadow_effort"],
                                                history=record["history"], work=record.get("work", ""))
    except Exception as error:
        record["error"] = repr(error)[:300]
    record["shadow_s"] = round(time.time() - started, 1)
    with SHADOW_LOCK:
        SHADOW_LOG.parent.mkdir(exist_ok=True)
        with open(SHADOW_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def describe_error(error):
    """Причина ошибки исполнителя словами сервера: у HTTPError — error.message из тела ответа."""
    if isinstance(error, urllib.error.HTTPError):
        try:
            raw = error.read().decode("utf-8", "replace")
        except Exception:
            raw = ""
        try:
            reason = json.loads(raw)["error"]["message"]
        except Exception:
            reason = raw.strip()
        return f"HTTP {error.code}: {reason[:300] or error.reason}"
    return repr(error)[:300]


def is_overflow(error, reason):
    """Исполнитель отказал, потому что разговор не влезает в окно (STRATA: «exceeds the context window»)."""
    text = reason.lower()
    return (isinstance(error, urllib.error.HTTPError) and error.code == 400
            and ("context window" in text or "context length" in text or "context_length" in text))


def overflow_error(reason):
    """Ошибка OpenAI «окно переполнено»: клиент узнаёт её и сжимает разговор, а не берёт текст за ответ."""
    return {"error": {"message": reason, "type": "invalid_request_error", "code": "context_length_exceeded"}}


def safe_route(body, workdir, session=None, emit=None):
    try:
        return route(body, workdir, session, emit)
    except Exception as error:  # исполнитель упал — говорим об этом, а не молчим
        reason = describe_error(error)
        log({"error": reason})
        if is_overflow(error, reason):  # «выше» тут не поможет: разговор надо сжать, это делает клиент
            return overflow_error(reason)
        return completion(ask_message(f"Исполнитель вернул ошибку: {reason}.", TIERS["ladder"]), "router")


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
    last = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    if payload.get("usage"):  # счётчик токенов исполнителя: по нему клиент сжимает разговор до переполнения
        last["usage"] = payload["usage"]
    chunks.append(last)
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
        # Пишет клиенту только этот поток: события исполнителя (local идёт потоком) и итог приходят через очередь.
        box, gone = queue.Queue(), threading.Event()

        def emit(event):
            if gone.is_set():  # клиент ушёл — обрываем чтение, исполнитель перестаёт генерировать
                raise ConnectionAbortedError("клиент отключился")
            box.put(("event", event))

        threading.Thread(target=lambda: box.put(("done", safe_route(body, workdir, session, emit))),
                         daemon=True).start()
        sent = False
        try:
            while True:
                try:
                    kind, item = box.get(timeout=KEEPALIVE_S)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if kind == "event":
                    self._event(item)
                    sent = True
                    continue
                payload = item
                break
            if payload.get("streamed"):
                pass  # всё, включая finish_reason и usage, уже ушло кусками
            elif payload.get("error"):  # заголовок 200 уже ушёл — ошибку поток несёт событием, как OpenAI
                self._event(payload)
            elif sent:  # поток оборвался посреди ответа: текст ошибки — событием ошибки, не продолжением ответа
                message = (payload.get("choices") or [{}])[0].get("message") or {}
                reason = (message.get("content") or "сбой исполнителя").split("\nВарианты:")[0]
                self._event({"error": {"message": reason, "type": "server_error"}})
            else:
                for chunk in to_chunks(payload):
                    self._event(chunk)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            gone.set()

    def _event(self, event):
        self.wfile.write(b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n\n")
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
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
        try:
            body = json.loads(raw.decode("utf-8-sig"))  # -sig: BOM в начале тела — тоже UTF-8
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self._json(400, {"error": {"message": "Тело запроса должно быть в кодировке UTF-8 "
                                                          "(JSON в теле, как в OpenAI).", "type": "invalid_request_error"}})
        workdir = (self.headers.get("X-Workdir") or workdir_from_system(body.get("messages") or [])
                   or os.environ.get("ROUTER_WORKDIR") or None)
        session = self.headers.get("x-opencode-session-id")
        if body.get("stream"):
            return self._stream(body, workdir, session)
        payload = safe_route(body, workdir, session)
        self._json(400 if payload.get("error") else 200, payload)


def main():
    global OLLAMA, JUDGE_MODEL, LOCAL_MODEL, LOCAL_BASE_URL
    load_env()  # .env читается до того, как берутся настройки, — иначе действуют значения по умолчанию
    OLLAMA = os.environ.get("OLLAMA_BASE_URL", OLLAMA)
    JUDGE_MODEL = os.environ.get("JUDGE_MODEL", JUDGE_MODEL)
    LOCAL_MODEL = os.environ.get("LOCAL_MODEL", LOCAL_MODEL)
    LOCAL_BASE_URL = os.environ.get("LOCAL_BASE_URL", LOCAL_BASE_URL)
    port = int(os.environ.get("ROUTER_PORT", "4000"))
    print(f"router on http://127.0.0.1:{port}/v1  judge={JUDGE_MODEL} local={LOCAL_MODEL} at {LOCAL_BASE_URL or OLLAMA}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
