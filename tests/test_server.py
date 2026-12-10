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
                              lambda *a, **k: {"action": "route", "tier": "local", "reason": "cascade_start"}),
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


if __name__ == "__main__":
    unittest.main()
