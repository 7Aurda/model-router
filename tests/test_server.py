"""Сценарии разговора через маршрутизатор — по находкам второго мнения 08.12.2026."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import server  # noqa: E402


def text(payload):
    return payload["choices"][0]["message"]["content"]


class Conversation(unittest.TestCase):
    def setUp(self):
        server.LEASES.clear()
        self.sent = []      # что ушло исполнителю local
        self.judged = []    # с какими задачами звали судью
        patches = [
            mock.patch.object(server, "log", lambda record: None),
            mock.patch.object(server, "run_openai", self.fake_openai),
            mock.patch.object(server.policy, "ask_judge", self.fake_judge),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.verdict = {"action": "ask", "tier": None, "options": ["local", "sonnet"],
                        "reason": "low_confidence", "explanation": "Сомневаюсь: local 0.5 / sonnet 0.4. Куда отправить?"}

    def fake_openai(self, base_url, model, body, api_key=None):
        self.sent.append([m["content"] for m in body["messages"] if m["role"] == "user"])
        return server.completion("ok", model)

    def fake_judge(self, task, *args, **kwargs):
        self.judged.append(task)
        return self.verdict

    def test_choice_sends_original_task_and_tool_steps_stay_on_tier(self):
        task = {"role": "user", "content": "Почини тест"}
        question = text(server.route({"model": "auto", "messages": [task]}, "D:/p"))
        self.assertIn(server.ASK_MARK, question)
        answered = [task, {"role": "assistant", "content": question}, {"role": "user", "content": "local"}]
        server.route({"model": "auto", "messages": answered}, "D:/p")
        self.assertEqual(self.sent[-1], ["Почини тест"])
        tool_step = answered + [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function",
                                                                   "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "file text"}]
        server.route({"model": "auto", "messages": tool_step}, "D:/p")
        self.assertEqual(self.sent[-1], ["Почини тест"])
        self.assertEqual(self.judged, ["Почини тест"])  # судья спрошен один раз, не про «local»

    def test_glm_without_key_is_a_question_the_router_recognizes(self):
        with mock.patch.dict(server.os.environ, {}, clear=False):
            server.os.environ.pop("GLM_API_KEY", None)
            msg = text(server.execute("glm", "medium", {"messages": []}, [], "c", "D:/p"))
        self.assertIn(server.ASK_MARK, msg)
        answered = [{"role": "user", "content": "x"}, {"role": "assistant", "content": msg},
                    {"role": "user", "content": "sonnet"}]
        self.assertEqual(server.pending_choice(answered), "sonnet")

    def test_claude_tier_without_workdir_asks_instead_of_running(self):
        messages = [{"role": "user", "content": "x"}]
        with mock.patch.object(server.claude_bridge, "run") as run:
            msg = text(server.execute("sonnet", "medium", {"messages": messages}, messages, "c", None))
        run.assert_not_called()
        self.assertIn(server.ASK_MARK, msg)

    def test_local_goes_to_local_base_url_when_set(self):
        with mock.patch.object(server, "run_openai", return_value={}) as run_openai:
            with mock.patch.object(server, "LOCAL_BASE_URL", "http://127.0.0.1:8090/v1"):
                server.execute("local", "medium", {"messages": []}, [], "c", None)
            self.assertEqual(run_openai.call_args[0][0], "http://127.0.0.1:8090/v1")
            with mock.patch.object(server, "LOCAL_BASE_URL", ""):
                server.execute("local", "medium", {"messages": []}, [], "c", None)
            self.assertEqual(run_openai.call_args[0][0], server.OLLAMA + "/v1")

    def test_two_conversations_same_first_line_differ_by_workdir(self):
        messages = [{"role": "user", "content": "привет"}]
        self.assertNotEqual(server.conversation_id(messages, "D:/a"), server.conversation_id(messages, "D:/b"))


class Cascade(unittest.TestCase):
    """«выше» — та же задача на следующую ступень лестницы замера; отвергнутый ответ исполнителю не идёт."""
    def setUp(self):
        server.LEASES.clear()
        self.calls = []
        patches = [
            mock.patch.object(server, "log", lambda record: None),
            mock.patch.object(server, "run_openai", lambda *a, **k: server.completion("local answer", "gemma")),
            mock.patch.object(server.policy, "ask_judge",
                              lambda *a, **k: {"action": "route", "tier": "local", "reason": "cascade_start", "p_private": 0.01}),
            mock.patch.object(server.claude_bridge, "run", self.fake_claude),
            mock.patch.dict(server.os.environ, {"GLM_API_KEY": ""}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def fake_claude(self, task, tier, effort, conv_id, cwd, history=""):
        self.calls.append((task, tier, effort, history))
        return {"text": "claude answer", "session_id": "s"}

    def say(self, messages):
        return text(server.route({"model": "auto", "messages": messages}, "D:/p"))

    def test_up_climbs_measured_ladder_with_original_task(self):
        task = {"role": "user", "content": "Докажи лемму"}
        first = self.say([task])
        self.assertEqual(first, "local answer")
        msgs = [task, {"role": "assistant", "content": first}, {"role": "user", "content": "выше"}]
        second = self.say(msgs)
        self.assertEqual(self.calls[-1][:3], ("Докажи лемму", "haiku", "medium"))  # glm без ключа пропущен
        self.assertNotIn("local answer", self.calls[-1][3])                       # отвергнутый ответ вычищен
        self.assertTrue(second.startswith("→ Claude Code · Haiku · effort medium"))
        msgs += [{"role": "assistant", "content": second}, {"role": "user", "content": "Выше!"}]
        self.say(msgs)
        self.assertEqual(self.calls[-1][1:3], ("haiku", "high"))

    def test_executor_body_has_no_rejected_answer(self):
        bodies = []
        def fake(base_url, model, body, api_key=None):
            bodies.append([m["content"] for m in body["messages"]])
            return server.completion("glm answer", model)
        task = {"role": "user", "content": "Переведи абзац"}
        msgs = [task, {"role": "assistant", "content": "плохой перевод"}, {"role": "user", "content": "выше"}]
        with mock.patch.object(server, "run_openai", fake), \
                mock.patch.dict(server.os.environ, {"GLM_API_KEY": "k", "GLM_BASE_URL": "http://x", "GLM_MODEL": "g"}):
            answer = self.say(msgs)
        self.assertEqual(bodies, [["Переведи абзац"]])
        self.assertTrue(answer.startswith("→ GLM"))

    def test_top_of_ladder_answers_without_calling_anyone(self):
        top = "→ Claude Code · Opus · effort max\n\nответ"
        msg = self.say([{"role": "user", "content": "x"}, {"role": "assistant", "content": top},
                        {"role": "user", "content": "выше"}])
        self.assertIn("Выше некуда", msg)
        self.assertEqual(self.calls, [])

    def test_glm_step_used_only_with_key(self):
        self.assertEqual(server.next_step(("local", None)), ("haiku", "medium"))
        with mock.patch.dict(server.os.environ, {"GLM_API_KEY": "k"}):
            self.assertEqual(server.next_step(("local", None)), ("glm", None))
        self.assertEqual(server.next_step(("glm", None)), ("haiku", "medium"))
        self.assertEqual(server.next_step(("sonnet", "low")), ("sonnet", "medium"))

    def test_word_inside_sentence_is_not_escalation(self):
        msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": "подними заголовок выше"}]
        self.assertIsNone(server.escalation_from(msgs))


class Bridge(unittest.TestCase):
    def test_max_effort_reaches_claude_cli(self):
        from router import claude_bridge
        done = mock.Mock(stdout='{"result": "ok", "session_id": "s"}', stderr="", returncode=0)
        with mock.patch.object(claude_bridge.subprocess, "run", return_value=done) as run, \
                mock.patch.object(claude_bridge, "_remember"):
            claude_bridge.run("t", "opus", "max", "conv-test", ".")
        command = run.call_args[0][0]
        self.assertEqual(command[command.index("--effort") + 1], "max")


class ClaudeExe(unittest.TestCase):
    def test_stale_path_falls_back_to_newest_installed_version(self):
        import tempfile
        from router import claude_bridge
        with tempfile.TemporaryDirectory() as appdata:
            for version in ("2.1.99", "2.1.341", "2.1.4"):
                exe = Path(appdata, "Claude", "claude-code", version, "abc", "claude.exe")
                exe.parent.mkdir(parents=True)
                exe.write_text("")
            stale = str(Path(appdata, "Claude", "claude-code", "2.1.335", "x", "claude.exe"))
            got = claude_bridge.claude_exe({"CLAUDE_EXE": stale, "APPDATA": appdata})
            self.assertIn("2.1.341", got)
            ok = str(Path(appdata, "Claude", "claude-code", "2.1.4", "abc", "claude.exe"))
            self.assertEqual(claude_bridge.claude_exe({"CLAUDE_EXE": ok, "APPDATA": appdata}), ok)


class Workdir(unittest.TestCase):
    def test_existing_dir_from_opencode_env_block(self):
        here = str(Path(__file__).resolve().parent)
        system = {"role": "system", "content": f"<env>\n  Working directory: {here}\n  Platform: win32\n</env>"}
        self.assertEqual(server.workdir_from_system([system]), here)

    def test_missing_dir_is_not_trusted(self):
        system = {"role": "system", "content": "  Working directory: Z:\\no\\such\\dir"}
        self.assertIsNone(server.workdir_from_system([system]))


class Explain(unittest.TestCase):
    def test_no_distribution_no_confidence_still_explains(self):
        from router import policy
        self.assertIn("не сообщена", policy.explain(None, None, policy.load_tiers()))


class Shadow(unittest.TestCase):
    """Теневой режим: раз в SHADOW_EVERY задач на local — вопрос до запуска; тень только после «да»."""

    def setUp(self):
        import tempfile
        server.LEASES.clear()
        server.SHADOW_COUNT.clear()
        server.SHADOW_SEEN[0] = 0
        self.tmp = Path(tempfile.mkdtemp())
        self.shadowed, self.sent, self.judged, self.work = [], [], [], []
        self.answer = None
        patches = [
            mock.patch.object(server, "log", lambda record: None),
            mock.patch.object(server, "SHADOW_LOG", self.tmp / "shadow.jsonl"),
            mock.patch.object(server, "run_openai", self.fake_openai),
            mock.patch.object(server, "spawn", lambda fn, *args: fn(*args)),  # без потока — для проверки
            mock.patch.object(server.claude_bridge, "shadow", self.fake_shadow),
            mock.patch.object(server.policy, "ask_judge", self.fake_judge),
            mock.patch.dict(server.os.environ, {"SHADOW_EVERY": "1", "SHADOW_DAILY_LIMIT": "20"}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.verdict = {"action": "route", "tier": "local", "effort": "medium", "reason": "cascade_start",
                        "domain": "code", "p_private": 0.01}

    def fake_openai(self, base_url, model, body, api_key=None):
        self.sent.append([server.text_of(m) for m in body["messages"]])
        return self.answer or server.completion("ответ local", model)

    def fake_judge(self, task, *args, **kwargs):
        self.judged.append(task)
        return dict(self.verdict)

    def fake_shadow(self, task, tier, effort, history="", work=""):
        self.shadowed.append((task, tier, history))
        self.work.append(work)
        return "ответ sonnet"

    def ask(self, messages, model="auto"):
        return text(server.route({"model": model, "messages": messages}, "D:/p"))

    def records(self):
        path = self.tmp / "shadow.jsonl"
        return [server.json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def test_shadow_sees_what_local_read_with_tools(self):
        task = {"role": "user", "content": "почему падает тест"}
        question = self.ask([task])
        yes = [task, {"role": "assistant", "content": question}, {"role": "user", "content": "да"}]
        call = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]}
        self.answer = {"choices": [{"message": call}]}
        self.ask(yes)                                   # local просит прочитать файл
        self.answer = None
        self.ask(yes + [call, {"role": "tool", "tool_call_id": "1", "content": "def f(): return 1/0"}])
        self.assertIn('→ вызов read({"path": "a.py"})', self.work[-1])
        self.assertIn("def f(): return 1/0", self.work[-1])
        self.assertIn("def f(): return 1/0", self.records()[0]["work"])

    def test_long_tool_result_is_cut(self):
        msgs = [{"role": "user", "content": "x"},
                {"role": "tool", "tool_call_id": "1", "content": "я" * (server.WORK_ITEM_LIMIT + 50)}]
        work = server.work_transcript(msgs)
        self.assertIn("обрезано: ещё 50 знаков", work)
        self.assertLess(len(work), server.WORK_ITEM_LIMIT + 200)

    def test_question_comes_before_local_runs(self):
        question = self.ask([{"role": "user", "content": "напиши функцию"}])
        self.assertTrue(question.startswith(server.SHADOW_TAG))
        self.assertEqual(self.sent, [])          # local ещё не запускался
        self.assertEqual(self.shadowed, [])

    def test_yes_runs_local_then_shadow_and_models_never_see_the_question(self):
        task = {"role": "user", "content": "напиши функцию"}
        question = self.ask([task])
        answer = self.ask([task, {"role": "assistant", "content": question}, {"role": "user", "content": "да"}])
        self.assertEqual(answer, "ответ local")
        self.assertEqual(self.sent, [["напиши функцию"]])
        self.assertEqual(self.judged, ["напиши функцию"])  # судья спрошен один раз
        self.assertEqual(self.shadowed, [("напиши функцию", "sonnet", "")])
        rec = self.records()[0]
        self.assertEqual((rec["local"], rec["shadow"], rec["judge"]["domain"]), ("ответ local", "ответ sonnet", "code"))

    def test_no_runs_local_without_shadow(self):
        task = {"role": "user", "content": "напиши функцию"}
        question = self.ask([task])
        answer = self.ask([task, {"role": "assistant", "content": question}, {"role": "user", "content": "нет"}])
        self.assertEqual(answer, "ответ local")
        self.assertEqual(self.sent, [["напиши функцию"]])
        self.assertEqual(self.shadowed, [])

    def test_other_reply_is_a_new_message_without_shadow(self):
        task = {"role": "user", "content": "напиши функцию"}
        question = self.ask([task])
        with mock.patch.dict(server.os.environ, {"SHADOW_EVERY": "0"}):
            self.ask([task, {"role": "assistant", "content": question}, {"role": "user", "content": "на Python"}])
        self.assertEqual(self.sent, [["напиши функцию", "на Python"]])
        self.assertEqual(self.shadowed, [])

    def test_asks_every_fifth_task(self):
        with mock.patch.dict(server.os.environ, {"SHADOW_EVERY": "5"}):
            asked = [self.ask([{"role": "user", "content": f"задача {i}"}]).startswith(server.SHADOW_TAG)
                     for i in range(10)]
        self.assertEqual(asked, [False] * 4 + [True] + [False] * 4 + [True])

    def test_shadow_waits_for_final_text_answer_of_agent_loop(self):
        task = {"role": "user", "content": "прочитай файл"}
        question = self.ask([task])
        self.answer = {"choices": [{"message": {"role": "assistant", "content": "",
                                                "tool_calls": [{"id": "1"}]}}]}
        convo = [task, {"role": "assistant", "content": question}, {"role": "user", "content": "да"}]
        self.ask(convo)
        self.assertEqual(self.shadowed, [])
        self.answer = None
        self.ask(convo + [{"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
                          {"role": "tool", "tool_call_id": "1", "content": "текст"}])
        self.ask(convo + [{"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
                          {"role": "tool", "tool_call_id": "1", "content": "текст"}])
        self.assertEqual(self.shadowed, [("прочитай файл", "sonnet", "")])  # один раз, по итоговому ответу

    def test_private_task_is_never_offered(self):
        self.verdict.update(reason="cascade_start", p_private=0.9)
        answer = self.ask([{"role": "user", "content": "мой паспорт 1234"}])
        self.assertEqual(answer, "ответ local")
        self.assertEqual(self.shadowed, [])

    def test_off_by_default_and_for_manual_model(self):
        with mock.patch.dict(server.os.environ, {"SHADOW_EVERY": ""}):
            self.assertEqual(self.ask([{"role": "user", "content": "x"}]), "ответ local")
        self.assertEqual(self.ask([{"role": "user", "content": "y"}], model="local"), "ответ local")

    def test_no_question_when_daily_limit_is_used_up(self):
        today = server.time.strftime("%Y-%m-%d")
        (self.tmp / "shadow.jsonl").write_text(
            "".join(server.json.dumps({"date": today, "task": str(i)}, ensure_ascii=False) + "\n" for i in range(3)),
            encoding="utf-8")
        with mock.patch.dict(server.os.environ, {"SHADOW_DAILY_LIMIT": "3"}):
            self.assertEqual(self.ask([{"role": "user", "content": "x"}]), "ответ local")


class ShadowBridge(unittest.TestCase):
    def test_shadow_has_no_tools_no_session_and_empty_cwd(self):
        from router import claude_bridge
        done = mock.Mock(stdout='{"result": "ok", "session_id": "s"}', stderr="", returncode=0)
        with mock.patch.object(claude_bridge.subprocess, "run", return_value=done) as run, \
                mock.patch.object(claude_bridge, "_remember") as remember:
            self.assertEqual(claude_bridge.shadow("t", "sonnet", "medium"), "ok")
        command = run.call_args[0][0]
        self.assertEqual(command[command.index("--tools") + 1], "")
        self.assertIn("--no-session-persistence", command)
        self.assertNotIn("--resume", command)
        self.assertEqual(run.call_args.kwargs["cwd"], str(claude_bridge.SHADOW_CWD))
        remember.assert_not_called()
        with mock.patch.object(claude_bridge.subprocess, "run", return_value=done) as run:
            claude_bridge.shadow("t", "sonnet", "medium", work="← результат:\nсодержимое a.py")
        self.assertIn("содержимое a.py", run.call_args[0][0][-1])


class PrivateEscalation(unittest.TestCase):
    """«выше» на задаче с признаком личных данных: перед первой ступенью Claude — вопрос пользователю."""

    def setUp(self):
        server.LEASES.clear()
        self.claude = []
        patches = [
            mock.patch.object(server, "log", lambda record: None),
            mock.patch.object(server, "run_openai", lambda *a, **k: server.completion("ответ local", "qwen")),
            mock.patch.object(server.policy, "ask_judge", lambda *a, **k: dict(self.verdict)),
            mock.patch.object(server.claude_bridge, "run", self.fake_claude),
            mock.patch.dict(server.os.environ, {"SHADOW_EVERY": "0", "GLM_API_KEY": ""}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.verdict = {"action": "route", "tier": "local", "effort": "medium", "reason": "private",
                        "p_private": 0.9}

    def fake_claude(self, task, tier, effort, conv_id, cwd, history=""):
        self.claude.append((task, tier))
        return {"text": "ответ claude", "session_id": "s"}

    def ask(self, messages):
        return text(server.route({"model": "auto", "messages": messages}, "D:/p"))

    def first(self):
        task = {"role": "user", "content": "разбери мой договор"}
        return [task, {"role": "assistant", "content": self.ask([task])}, {"role": "user", "content": "выше"}]

    def test_up_on_private_task_asks_before_claude(self):
        question = self.ask(self.first())
        self.assertTrue(question.startswith(server.PRIVATE_TAG))
        self.assertIn("Claude Haiku", question)
        self.assertEqual(self.claude, [])

    def test_yes_sends_to_claude(self):
        convo = self.first()
        convo += [{"role": "assistant", "content": self.ask(convo)}, {"role": "user", "content": "да"}]
        self.assertIn("ответ claude", self.ask(convo))
        self.assertEqual(self.claude, [("разбери мой договор", "haiku")])

    def test_no_keeps_task_away_from_claude_and_answer_in_history(self):
        convo = self.first()
        convo += [{"role": "assistant", "content": self.ask(convo)}, {"role": "user", "content": "нет"}]
        ack = self.ask(convo)
        self.assertIn("не отправляю", ack)
        self.assertEqual(self.claude, [])
        later = convo + [{"role": "assistant", "content": ack}, {"role": "user", "content": "сократи"}]
        cleaned = server.clean_private(server.clean_shadow(later))
        self.assertEqual([server.text_of(m) for m in cleaned], ["разбери мой договор", "ответ local", "сократи"])

    def test_judge_down_up_asks_before_claude(self):
        # судья не ответил — есть ли личные данные, неизвестно: перед Claude тоже вопрос
        self.verdict = server.policy.judge_unavailable("URLError")
        convo = self.first()
        question = self.ask(convo)
        self.assertTrue(question.startswith(server.PRIVATE_TAG))
        self.assertIn("не проверен", question)
        self.assertEqual(self.claude, [])
        convo += [{"role": "assistant", "content": question}, {"role": "user", "content": "да"}]
        self.assertIn("ответ claude", self.ask(convo))

    def test_unknown_flag_is_rechecked_before_asking(self):
        # в листе признака нет (судья лежал), а к моменту «выше» он ожил и личных данных не видит — без вопроса
        self.verdict = server.policy.judge_unavailable("URLError")
        convo = self.first()
        self.verdict = {"action": "route", "tier": "local", "effort": "medium", "reason": "cascade_start",
                        "p_private": 0.01}
        self.assertIn("ответ claude", self.ask(convo))

    def test_not_private_goes_up_without_question(self):
        self.verdict.update(reason="cascade_start", p_private=0.01)
        self.assertIn("ответ claude", self.ask(self.first()))
        self.assertEqual(self.claude, [("разбери мой договор", "haiku")])

    def test_already_in_claude_goes_further_without_question(self):
        convo = self.first()
        convo += [{"role": "assistant", "content": self.ask(convo)}, {"role": "user", "content": "да"}]
        answer = self.ask(convo)
        self.ask(convo + [{"role": "assistant", "content": answer}, {"role": "user", "content": "выше"}])
        self.assertEqual([t for _, t in self.claude], ["haiku", "haiku"])  # haiku·medium → haiku·high


class ExecutorError(unittest.TestCase):
    def test_http_error_shows_server_reason(self):
        import io
        import urllib.error
        body = b'{"error": {"message": "this server was started without the vision encoder"}}'
        error = urllib.error.HTTPError("http://x/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(body))
        with mock.patch.object(server, "route", side_effect=error), mock.patch.object(server, "log"):
            reply = server.safe_route({"messages": [{"role": "user", "content": "hi"}]}, ".")
        text = reply["choices"][0]["message"]["content"]
        self.assertIn("without the vision encoder", text)
        self.assertIn("400", text)


OVERFLOW = (b'{"error": {"message": "request exceeds the context window: the prompt (130325 tokens) leaves 739 of '
            b'the 131072-token context, fewer than the 1024 an answer needs; Strata never truncates requests."}}')


class ContextOverflow(unittest.TestCase):
    """Переполнение окна у исполнителя — ошибка OpenAI для клиента, а не реплика «Куда отправить?»:
    реплику OpenCode принимает за ответ (и за сводку при /compact), ошибку — узнаёт как переполнение."""

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import ThreadingHTTPServer
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def overflow(self, *args, **kwargs):
        import io
        import urllib.error
        raise urllib.error.HTTPError("http://x/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(OVERFLOW))

    def post(self, stream):
        import json as jsonlib
        import urllib.error
        import urllib.request
        raw = jsonlib.dumps({"model": "local", "stream": stream,
                             "messages": [{"role": "user", "content": "привет"}]}).encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=raw,
                                         method="POST", headers={"Content-Type": "application/json"})
        with mock.patch.object(server, "route", side_effect=self.overflow), mock.patch.object(server, "log"):
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    return response.status, response.read().decode("utf-8")
            except urllib.error.HTTPError as error:
                return error.code, error.read().decode("utf-8")

    def test_plain_request_gets_400_context_length_exceeded(self):
        import json as jsonlib
        code, text = self.post(stream=False)
        self.assertEqual(code, 400)
        error = jsonlib.loads(text)["error"]
        self.assertEqual(error["code"], "context_length_exceeded")
        self.assertIn("exceeds the context window", error["message"])
        self.assertNotIn("Куда отправить", text)

    def test_stream_gets_error_event_not_reply(self):
        import json as jsonlib
        _, text = self.post(stream=True)
        events = [jsonlib.loads(line[6:]) for line in text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        self.assertEqual([e["error"]["code"] for e in events if "error" in e], ["context_length_exceeded"])
        self.assertFalse([e for e in events if e.get("choices")], "реплики ассистента быть не должно")
        self.assertNotIn("Куда отправить", text)

    def test_other_executor_error_still_asks(self):
        import io
        import urllib.error
        error = urllib.error.HTTPError("http://x", 500, "Server Error", {}, io.BytesIO(b'{"error": {"message": "boom"}}'))
        with mock.patch.object(server, "route", side_effect=error), mock.patch.object(server, "log"):
            reply = server.safe_route({"messages": [{"role": "user", "content": "hi"}]}, ".")
        self.assertIn("Куда отправить", reply["choices"][0]["message"]["content"])


class StreamUsage(unittest.TestCase):
    """Счётчик токенов исполнителя доходит до клиента в потоке: по нему OpenCode сжимает разговор заранее."""

    def test_usage_in_stream(self):
        payload = server.completion("ок", "local")
        payload["usage"] = {"prompt_tokens": 120000, "completion_tokens": 7, "total_tokens": 120007}
        chunks = server.to_chunks(payload)
        self.assertEqual([c["usage"]["prompt_tokens"] for c in chunks if c.get("usage")], [120000])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_reply_with_null_error_is_reply(self):
        """Ответ исполнителя с полем "error": null — обычный ответ, а не ошибка (так отвечают некоторые серверы)."""
        import json as jsonlib
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        reply = {**server.completion("ок", "local"), "error": None}
        try:
            for stream in (False, True):
                raw = jsonlib.dumps({"model": "local", "stream": stream,
                                     "messages": [{"role": "user", "content": "привет"}]}).encode("utf-8")
                request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                                 data=raw, method="POST", headers={"Content-Type": "application/json"})
                with mock.patch.object(server, "safe_route", return_value=reply), \
                        urllib.request.urlopen(request, timeout=10) as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn('"content": "ок"', response.read().decode("utf-8"))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_no_usage_no_field(self):
        self.assertFalse([c for c in server.to_chunks(server.completion("ок", "router")) if "usage" in c])


class BadEncoding(unittest.TestCase):
    """Тело POST не в UTF-8 (кириллица в cp1251): сервер отвечает 400 в формате OpenAI, а не рвёт соединение."""

    @classmethod
    def setUpClass(cls):
        from http.server import ThreadingHTTPServer
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        import threading
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, raw):
        import json as jsonlib
        import urllib.error
        import urllib.request
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=raw,
                                         method="POST", headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=5):
                self.fail("ожидался HTTP 400, соединение не оборвано")
        except urllib.error.HTTPError as error:
            return error.code, jsonlib.loads(error.read().decode("utf-8"))

    def test_cp1251_body_gets_openai_400(self):
        raw = '{"messages": [{"role": "user", "content": "привет"}]}'.encode("cp1251")
        code, payload = self.post(raw)
        self.assertEqual(code, 400)
        self.assertIn("UTF-8", payload["error"]["message"])

    def test_utf8_bom_body_is_accepted(self):
        """BOM в начале тела (так шлют некоторые клиенты, например PowerShell) — это UTF-8, не ошибка."""
        import urllib.request
        raw = b"\xef\xbb\xbf" + '{"messages": [{"role": "user", "content": "привет"}]}'.encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=raw,
                                         method="POST", headers={"Content-Type": "application/json"})
        with mock.patch.object(server, "safe_route", return_value=server.completion("ок", "local")) as routed:
            with urllib.request.urlopen(request, timeout=5) as response:
                self.assertEqual(response.status, 200)
        self.assertEqual(routed.call_args[0][0]["messages"][0]["content"], "привет")

    def test_broken_utf8_body_gets_openai_400(self):
        code, payload = self.post(b'{"messages": [{"role": "user", "content": "\xff\xfe"}]}')
        self.assertEqual(code, 400)
        self.assertIn("UTF-8", payload["error"]["message"])


if __name__ == "__main__":
    unittest.main()
