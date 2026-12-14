"""Провайдер Inspect `claudecode/<model>-<effort>`: каждый вызов — `claude -p` по подписке.

Пример: --model claudecode/haiku-medium. Инструменты Claude Code выключены (`--tools ""`),
сессии не сохраняются, пользовательские настройки и CLAUDE.md не подмешиваются
(чистый CLAUDE_CONFIG_DIR), токен — CLAUDE_CODE_OAUTH_TOKEN из model-router/.env.
"""
import asyncio, json, os, tempfile
from pathlib import Path

from inspect_ai.model import ModelAPI, ModelOutput, modelapi, ModelUsage
from inspect_ai.model._chat_message import ChatMessageSystem

ROOT = Path(__file__).resolve().parents[3]          # D:\Work\Projects\model-router
SYSTEM = ("You are answering an evaluation task. Answer the task directly in your reply, "
          "following its instructions and output format exactly. Do not ask questions.")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
CALLS = ROOT / "logs" / "inspect" / "claude-calls.jsonl"


def _load_env():
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _env(config_dir):
    keep = {"CLAUDE_CODE_OAUTH_TOKEN"}
    env = {k: v for k, v in os.environ.items()
           if k in keep or not (k.startswith("CLAUDE") or k.startswith("ANTHROPIC"))}
    env["CLAUDE_CONFIG_DIR"] = config_dir
    return env


def _text(message):
    c = message.content
    if isinstance(c, str):
        return c
    return "\n".join(getattr(part, "text", "") for part in c if getattr(part, "type", "") == "text")


@modelapi(name="claudecode")
class ClaudeCodeAPI(ModelAPI):
    def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, config=config)
        name, _, effort = model_name.rpartition("-")
        if effort not in EFFORTS:
            raise ValueError(f"model must be <model>-<effort>, effort in {EFFORTS}: {model_name}")
        self.model, self.effort = name, effort
        _load_env()
        if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            raise RuntimeError("CLAUDE_CODE_OAUTH_TOKEN не найден в model-router/.env")
        # тот же поиск, что у моста маршрутизатора: CLAUDE_EXE из .env устаревает после обновления приложения
        import sys
        root = str(Path(__file__).resolve().parents[3])
        if root not in sys.path:
            sys.path.insert(0, root)
        from router.claude_bridge import claude_exe
        self.exe = claude_exe()
        self.workdir = tempfile.mkdtemp(prefix="claude-eval-")
        self.config_dir = tempfile.mkdtemp(prefix="claude-eval-config-")

    def max_connections(self):
        return 1

    async def generate(self, input, tools, tool_choice, config):
        system = "\n\n".join(_text(m) for m in input if isinstance(m, ChatMessageSystem))
        turns = [m for m in input if not isinstance(m, ChatMessageSystem)]
        if len(turns) == 1:
            prompt = _text(turns[0])
        else:
            prompt = "\n\n".join(f"[{m.role}]\n{_text(m)}" for m in turns)
        command = [self.exe, "-p", "--model", self.model, "--effort", self.effort,
                   "--output-format", "json", "--tools", "", "--no-session-persistence",
                   "--disable-slash-commands", "--strict-mcp-config",
                   "--system-prompt", SYSTEM + ("\n\n" + system if system else "")]
        proc = await asyncio.create_subprocess_exec(
            *command, cwd=self.workdir, env=_env(self.config_dir),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(prompt.encode("utf-8")), timeout=1800)
        try:
            data = json.loads(out.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            raise RuntimeError(f"claude -p: не JSON (код {proc.returncode}): "
                               f"{out[-300:]!r} {err[-300:]!r}")
        CALLS.parent.mkdir(parents=True, exist_ok=True)
        with CALLS.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"model": self.model, "effort": self.effort, "is_error": data.get("is_error"),
                                "cost_usd": data.get("total_cost_usd"), "ms": data.get("duration_ms"),
                                "usage": data.get("usage")}, ensure_ascii=False) + "\n")
        if data.get("is_error"):
            raise RuntimeError(f"claude -p error: {str(data.get('result'))[:300]}")
        u = data.get("usage") or {}
        usage = ModelUsage(input_tokens=u.get("input_tokens", 0) or 0,
                           output_tokens=u.get("output_tokens", 0) or 0,
                           total_tokens=(u.get("input_tokens", 0) or 0) + (u.get("output_tokens", 0) or 0))
        output = ModelOutput.from_content(model=f"{self.model}-{self.effort}", content=data.get("result") or "")
        output.usage = usage
        return output
