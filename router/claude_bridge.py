"""Мост в Claude Code по подписке: `claude -p --model X` в каталоге проекта.

Флаги сверены с `claude --help` сборки 2.1.335: -p, --model, --effort, --session-id,
--resume, --output-format json (поля result, session_id, is_error — замер пробой 08.12.2026).
Один разговор (conv_id от server.conversation_id) = одна сессия Claude Code: первый вызов
задаёт --session-id, следующие идут через --resume. Если Claude пришёл на середину разговора,
который до него вели local/GLM, прежние ходы подаются в первый вызов текстом.
Запуск без окна не задаёт вопросов интерактивно: разрешения берутся из
.claude/settings.json проекта, остальное Claude возвращает текстом.
"""
import json
import os
import subprocess
import threading
import uuid
from pathlib import Path

STATE = Path(__file__).resolve().parents[1] / "logs" / "claude-sessions.json"
MODELS = {"haiku": "haiku", "sonnet": "sonnet", "opus": "opus"}
TIMEOUT_S = int(os.environ.get("CLAUDE_TIMEOUT_S", "1800"))
KEEP = {"CLAUDE_CODE_OAUTH_TOKEN"}
STATE_LOCK = threading.Lock()


def _sessions():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _remember(conv_id, session_id):
    with STATE_LOCK:  # сервер многопоточный: чтение-правка-запись под одной блокировкой
        sessions = _sessions()
        sessions[conv_id] = session_id
        STATE.parent.mkdir(exist_ok=True)
        STATE.write_text(json.dumps(sessions, ensure_ascii=False, indent=1), encoding="utf-8")


def _clean_env():
    """Без переменных родительской сессии Claude Code (иначе дочерний процесс ждёт хост-авторизацию);
    авторизация — токен `claude setup-token` из .env (CLAUDE_CODE_OAUTH_TOKEN)."""
    return {k: v for k, v in os.environ.items()
            if k in KEEP or not (k.startswith("CLAUDE") or k.startswith("ANTHROPIC"))}


def claude_exe(env=None):
    """CLAUDE_EXE, если файл на месте; иначе — claude.exe самой новой версии, что ставит приложение Claude.
    Обновление приложения удаляет прежнюю версию (10.12.2026: 2.1.335 → 2.1.341), и путь в .env устаревает."""
    env = os.environ if env is None else env
    configured = env.get("CLAUDE_EXE")
    if configured and Path(configured).exists():
        return configured
    root = Path(env.get("APPDATA", "")) / "Claude" / "claude-code"
    found = []
    for exe in root.glob("*/*/claude.exe"):
        try:
            found.append((tuple(int(x) for x in exe.parent.parent.name.split(".")), exe))
        except ValueError:
            continue
    if found:
        return str(max(found)[1])
    return configured or "claude"


def run(task, tier, effort, conv_id, cwd, history=""):
    with STATE_LOCK:
        known = _sessions().get(conv_id)
    command = [claude_exe(), "-p", "--model", MODELS[tier],
               "--output-format", "json"]
    if effort in ("low", "medium", "high", "max"):  # max — верхняя ступень лестницы, замерена 09.12.2026
        command += ["--effort", effort]
    prompt = task
    if known:
        command += ["--resume", known]
    else:
        known = str(uuid.uuid4())
        command += ["--session-id", known]
        if history:
            prompt = f"Прежние ходы этого разговора (вели другие модели):\n{history}\n\nТекущая задача:\n{task}"
    result = _call(command, prompt, cwd)
    _remember(conv_id, result.get("session_id") or known)
    return {"text": result.get("result") or "", "session_id": result.get("session_id") or known}


def _call(command, prompt, cwd):
    done = subprocess.run(command + [prompt], cwd=cwd, env=_clean_env(), capture_output=True,
                          text=True, encoding="utf-8", timeout=TIMEOUT_S)
    try:
        result = json.loads(done.stdout)
    except ValueError:
        raise RuntimeError(f"claude exit {done.returncode}: {(done.stderr or done.stdout)[:300]}")
    if result.get("is_error"):
        raise RuntimeError(f"Claude Code: {result.get('result')}")
    return result


SHADOW_CWD = STATE.parent / "shadow-cwd"


def shadow(task, tier, effort, history="", work=""):
    """Теневой ответ для сравнения с локальным: только текст. Без инструментов (`--tools ""`) — ничего
    не читает и не меняет в проекте; без сохранения сессии — не смешивается с сессиями разговора;
    в пустом каталоге — без CLAUDE.md проекта. Флаги сверены с `claude --help` 2.1.345."""
    command = [claude_exe(), "-p", "--model", MODELS[tier], "--output-format", "json",
               "--tools", "", "--no-session-persistence"]
    if effort in ("low", "medium", "high", "max"):
        command += ["--effort", effort]
    prompt = f"Прежние ходы этого разговора:\n{history}\n\nТекущая задача:\n{task}" if history else task
    if work:  # что local прочитала инструментами по этой задаче — тени то же самое, для честного сравнения
        prompt += ("\n\nЧто уже сделано и прочитано в проекте по этой задаче (вызовы инструментов и их результаты):\n"
                   f"{work}\n\nИнструментов у тебя нет: ответь на задачу текстом, опираясь на эти результаты.")
    SHADOW_CWD.mkdir(parents=True, exist_ok=True)
    return _call(command, prompt, str(SHADOW_CWD)).get("result") or ""
