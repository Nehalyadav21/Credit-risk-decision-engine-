"""Run after `python -m engine.build`. Locks the reported numbers and the assistant's guardrails."""
from types import SimpleNamespace

import pytest

from assistant.assistant import GeminiAssistant, OfflineAssistant
from assistant.grounding import ungrounded_numbers
from engine.service import CreditEngine


@pytest.fixture(scope="module")
def engine():
    return CreditEngine()


def test_data_and_model(engine):
    m = engine.metrics
    assert m["data"]["raw_loans"] == 163_987
    assert m["data"]["model_loans"] == 163_935
    assert m["holdout"]["auc"] > 0.69
    # Model must be roughly calibrated: mean PD within 1pt of the default rate.
    assert abs(m["holdout"]["mean_pd"] - m["holdout"]["default_rate"]) < 0.01


def test_cutoff_and_scenarios(engine):
    base = engine.run_scenario("base")
    rec = engine.run_scenario("recession")
    rate = engine.run_scenario("rate_plus_2")
    assert 0.80 < base["approval_rate"] < 0.86
    assert base["expected_loss_reduction"] > 0.35
    # Stress should approve fewer loans at the same cutoff.
    assert rec["approval_rate"] < rate["approval_rate"] < base["approval_rate"]


def test_cutoff_for_approval_rate(engine):
    r = engine.cutoff_for_approval_rate(0.70)
    assert abs(r["approval_rate"] - 0.70) < 0.002


def test_explanations_add_up(engine):
    import numpy as np
    row = engine.holdout.head(50)
    contrib = engine.explainer.contributions(row)
    from engine.model import predict_pd
    p = predict_pd(engine.model, row)
    logit = np.log(p / (1 - p))
    assert np.allclose(contrib.sum(axis=1) + engine.explainer.base_value, logit, atol=1e-6)


def test_reasons_match_decision(engine):
    lid = int(engine.holdout.loan_id.iloc[1])
    r = engine.explain_loan(lid)
    want = "raises risk" if r["decision"] == "reject" else "lowers risk"
    assert r["reasons"] and all(x["direction"] == want for x in r["reasons"])


def test_offline_answers_are_grounded(engine):
    bot = OfflineAssistant(engine)
    for q in ["What happens in a recession?", "Compare all scenarios", "What cutoff gives an approval rate of 75%?",
              "Any drift?", "How good is the model?", "What if interest rates rise and the cutoff is 0.25?"]:
        a = bot.ask(q)
        assert a.tool_calls, q
        assert ungrounded_numbers(a.text, [c[2] for c in a.tool_calls], q) == [], q


def test_grounding_catches_invented_numbers(engine):
    r = engine.run_scenario("recession")
    assert ungrounded_numbers("Approval falls to 55.0% and losses hit $12.3M", [r]) == ["55.0%", "$12.3M"]
    assert ungrounded_numbers(f"Approval is {r['approval_rate'] * 100:.1f}%", [r]) == []


class _FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)

    def generate_content(self, **_):
        return self.replies.pop(0)


def _fc_reply(name, args):
    return SimpleNamespace(function_calls=[SimpleNamespace(name=name, args=args)], text=None,
                           candidates=[SimpleNamespace(content="model-turn")])


def _text_reply(text):
    return SimpleNamespace(function_calls=None, text=text, candidates=[])


def test_gemini_loop_grounded(engine):
    r = engine.run_scenario("recession")
    text = f"In a recession the engine approves {r['approval_rate'] * 100:.1f}% of applicants."
    client = SimpleNamespace(models=_FakeModels([_fc_reply("run_scenario", {"scenario": "recession"}),
                                                 _text_reply(text)]))
    a = GeminiAssistant(engine, api_key="test", client=client).ask("recession?")
    assert a.grounded and a.mode == "gemini" and a.text == text
    assert a.tool_calls[0][0] == "run_scenario"


def test_gemini_hallucination_is_blocked(engine):
    client = SimpleNamespace(models=_FakeModels([_fc_reply("run_scenario", {"scenario": "recession"}),
                                                 _text_reply("Approval drops to 41.7% and defaults double.")]))
    a = GeminiAssistant(engine, api_key="test", client=client).ask("What happens in a recession?")
    assert not a.grounded and "41.7%" in a.flagged
    assert "withheld" in a.text
