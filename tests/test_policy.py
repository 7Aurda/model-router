"""Проверки правил маршрута: python -m unittest discover -s tests (из корня model-router)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import policy  # noqa: E402

TIERS = policy.load_tiers()


def answers(tier_probs, private=0.05, effort="medium", domain="code"):
    choice = max(tier_probs, key=tier_probs.get)
    return {
        "tier": {"type": "choice", "choice": choice, "confidence": tier_probs[choice],
                 "probabilities": tier_probs},
        "effort": {"type": "choice", "choice": effort, "confidence": 0.9,
                   "probabilities": {"low": 0.05, "medium": 0.9, "high": 0.05}
                   if effort == "medium" else None},
        "domain": {"type": "choice", "choice": domain, "confidence": 0.95},
        "private": {"type": "noul", "noul": private},  # форма ответа Ollama clef-flash
    }


def dist(**probs):
    full = {name: 0.0 for name in TIERS["tier"]}
    full.update(probs)
    return full


class Decide(unittest.TestCase):
    def test_confident_hint_goes_to_tier_at_first_step_effort(self):
        result = policy.decide(answers(dist(sonnet=0.94, opus=0.04, haiku=0.02), effort="high"), TIERS)
        self.assertEqual((result["action"], result["tier"], result["effort"]), ("route", "sonnet", "medium"))

    def test_doubt_starts_cascade_on_local(self):
        result = policy.decide(answers(dist(sonnet=0.46, haiku=0.41, local=0.13)), TIERS)
        self.assertEqual((result["action"], result["tier"], result["reason"]), ("route", "local", "cascade_start"))

    def test_hint_just_below_threshold_is_local(self):
        result = policy.decide(answers(dist(opus=0.89, sonnet=0.11)), TIERS)
        self.assertEqual(result["tier"], "local")

    def test_private_forces_local_even_for_opus(self):
        result = policy.decide(answers(dist(opus=0.97, sonnet=0.03), private=0.8), TIERS)
        self.assertEqual((result["action"], result["tier"]), ("route", "local"))

    def test_unknown_choice_is_rejected(self):
        bad = answers(dist(sonnet=1.0))
        bad["tier"]["choice"] = "gpt"
        with self.assertRaises(ValueError):
            policy.decide(bad, TIERS)

    def test_judge_down_starts_on_local(self):
        result = policy.ask_judge("x", "http://127.0.0.1:9/v1/systemone", "m", TIERS, timeout=1)
        self.assertEqual((result["action"], result["tier"], result["reason"]), ("route", "local", "judge_unavailable"))

    def test_request_asks_difficulty_tiers_without_unmeasured_glm(self):
        request = policy.build_request("task", "Cloudflare/clef-flash", TIERS)
        self.assertEqual(list(request["questions"]["tier"]["criteria"]), ["local", "haiku", "sonnet", "opus"])
        self.assertEqual(TIERS["version"], "tiers-v1-difficulty")


class Stream(unittest.TestCase):
    def test_tool_calls_stream_with_index_and_finish(self):
        from router.server import to_chunks
        payload = {"id": "x", "model": "m", "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}}]}}]}
        chunks = to_chunks(payload)
        call = chunks[1]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual((call["index"], call["function"]["name"]), (0, "read"))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")


if __name__ == "__main__":
    unittest.main()
