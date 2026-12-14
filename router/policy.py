"""Маршрут задачи по ответу судьи с Jev-протоколом (/v1/systemone).

Судья (Clef-flash локально или Jev) только раскладывает вероятности по вариантам;
решение принимает этот код. Приёмы взяты из teo-nex/jev-codex-harness (MIT):
независимые вопросы над одним state, проверка формы ответа (_validated_choice),
порог уверенности.

Каскад (решение пользователя 10.12.2026): задача начинается на local, а судья лишь подсказывает.
Сверка 350 задач эталона (bench/judge_eval.py, критерии tiers-v1) показала: трудность по тексту
судья различает слабо (AUC «не local» 0.77, внутри набора 0.63–0.68), а при уверенности ≥ 0.90
ошибается редко (22 задачи, 21 точно, 1 ниже нужного). Поэтому ярус выше local — только при такой
уверенности; иначе, при сомнении и при сбое судьи — local, а подъём делает пользователь словом «выше».
"""
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

TIERS_PATH = Path(__file__).with_name("tiers-v1.json")
# Замер 10.12.2026 (см. выше): при 0.90 подсказка судьи почти не ошибается; ниже — растёт переплата.
CONFIDENCE_THRESHOLD = 0.90
# Догадка до замера: P(private) выше этого уводит задачу на local.
PRIVATE_THRESHOLD = 0.5
JUDGE_TIMEOUT_S = 15
# судья закрепляется в памяти каждым запросом: выгруженный игрой или чужой моделью, он возвращается навсегда,
# а не на 5 минут Ollama по умолчанию (иначе после простоя первый ответ ждёт загрузки ~6 с — замер 15.12)
JUDGE_KEEP_ALIVE = int(os.environ.get("JUDGE_KEEP_ALIVE") or -1)


def load_tiers(path=TIERS_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_questions(tiers):
    return {
        "tier": {"type": "choice", "instructions": tiers["tier_instructions"],
                 "criteria": tiers["tier"]},
        "effort": {"type": "choice",
                   "instructions": "Choose sufficient reasoning depth for the remaining work, independently of tier.",
                   "criteria": tiers["effort"]},
        "domain": {"type": "choice", "instructions": "What kind of work is this?",
                   "criteria": tiers["domain"]},
        "private": {"type": "noul", "instructions": tiers["private_instructions"]},
    }


def build_request(task, model, tiers=None, history=""):
    """state: текущая реплика плюс прежние ходы — «да, продолжай» без истории не классифицируется,
    а личные данные из ранних ходов уходят исполнителю вместе со всей историей."""
    tiers = tiers or load_tiers()
    state = {"task": task, "earlier_conversation": history} if history else {"task": task}
    return {"model": model, "state": state, "questions": build_questions(tiers), "keep_alive": JUDGE_KEEP_ALIVE}


def _choice(answers, name, options):
    """Проверка choice-ответа — по _validated_choice из jev routing_policy.py."""
    answer = answers.get(name)
    if not isinstance(answer, dict) or answer.get("choice") not in options:
        raise ValueError(f"bad {name} answer")
    probs = answer.get("probabilities")
    if probs is not None:
        if set(probs) != set(options):
            raise ValueError(f"incomplete {name} distribution")
        values = list(probs.values())
        if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
               or not 0 <= p <= 1 for p in values) or abs(sum(values) - 1) > 0.02:
            raise ValueError(f"invalid {name} probabilities")
    conf = answer.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        conf = probs[answer["choice"]] if probs else None
    return answer["choice"], probs, conf


def _noul(answers, name):
    """noul-ответ: вероятность «да». Форма у провайдеров разная — берём известные поля."""
    answer = answers.get(name)
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        return float(answer)
    if isinstance(answer, dict):
        # "noul" — поле ответа Ollama /v1/systemone для clef-flash (замер пробой 08.12.2026)
        for key in ("noul", "probability", "p_true", "value", "score"):
            value = answer.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        probs = answer.get("probabilities")
        if isinstance(probs, dict) and "true" in probs:
            return float(probs["true"])
    raise ValueError(f"bad {name} answer")


def _top_two(probs):
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:2]


def _side_choice(answers, name, options):
    """effort и domain на маршрут не влияют: кривой ответ — None, а не отказ от всего решения."""
    try:
        return _choice(answers, name, options)[0]
    except ValueError:
        return None


def decide(answers, tiers=None, threshold=CONFIDENCE_THRESHOLD):
    """Ответ судьи → {"action": "route", "tier": ...}: local, либо уверенная подсказка судьи."""
    tiers = tiers or load_tiers()
    p_private = _noul(answers, "private")   # первым: признак личных данных не должен пропасть из-за других ответов
    try:
        tier, tier_probs, tier_conf = _choice(answers, "tier", tiers["tier"])
    except ValueError as error:
        if p_private > PRIVATE_THRESHOLD:
            return {**judge_unavailable(type(error).__name__), "p_private": round(p_private, 3)}
        raise
    effort = _side_choice(answers, "effort", tiers["effort"])
    domain = _side_choice(answers, "domain", tiers["domain"])
    base = {"effort": effort, "domain": domain, "p_private": round(p_private, 3),
            "tier_probabilities": tier_probs, "confidence": tier_conf,
            "version": tiers["version"]}
    if p_private > PRIVATE_THRESHOLD:
        return {**base, "action": "route", "tier": "local", "reason": "private"}
    if tier != "local" and tier_conf is not None and tier_conf >= threshold:
        # effort первой ступени яруса — как в замеренной лестнице (medium); ответ судьи про effort не сверен
        return {**base, "action": "route", "tier": tier, "effort": "medium", "judge_effort": effort,
                "reason": "confident_hint"}
    return {**base, "action": "route", "tier": "local", "reason": "cascade_start"}


def explain(tier_probs, tier_conf, tiers):
    """Короткое объяснение сомнения из вероятностей — судья текста не пишет."""
    if not tier_probs:
        shown = f"{tier_conf:.2f}" if tier_conf is not None else "не сообщена"
        return f"Сомневаюсь: уверенность судьи {shown}, распределения нет. Куда отправить?"
    (a, pa), (b, pb) = _top_two(tier_probs)
    ladder = tiers["ladder"]
    gap = abs(ladder.index(a) - ladder.index(b))
    hint = "соседние ярусы" if gap == 1 else "ярусы далеко друг от друга — задача читается двояко"
    return f"Сомневаюсь: {a} {pa:.2f} / {b} {pb:.2f} ({hint}). Куда отправить?"


def judge_unavailable(error):
    """Судья не ответил — каскад начинается с local, как при сомнении; сбой виден в журнале решений."""
    return {"action": "route", "tier": "local", "reason": "judge_unavailable", "error": error}


def ask_judge(task, endpoint, model, tiers=None, timeout=JUDGE_TIMEOUT_S, api_key=None, history=""):
    """POST /v1/systemone → решение. Сбой судьи — local (начало каскада), причина пишется в решение."""
    tiers = tiers or load_tiers()
    body = json.dumps(build_request(task, model, tiers, history), ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as stream:
            response = json.load(stream)
        return decide(response.get("answers") or {}, tiers)
    except (OSError, ValueError, urllib.error.URLError, TimeoutError) as error:
        return judge_unavailable(type(error).__name__)
