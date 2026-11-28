"""Recruiter-facing behaviour: single profile source, claim validation, salary safety, fallbacks, lead notify."""
import json
import urllib.error
from dataclasses import replace

import pytest

from askudit import notify
from askudit.brain import GroqBrain, load_system_prompt
from askudit.config import PROJECT_ROOT
from askudit.guards import check_grounding, classify_input, find_money
from askudit.knowledge import KnowledgeBase
from askudit.offline import handoff_text
from askudit.service import AgentService
from askudit.store import Store
from askudit.tools import CaptureLeadIn


@pytest.fixture()
def kb():
    return KnowledgeBase.load(PROJECT_ROOT / "knowledge", None, False)


def test_profile_yaml_is_the_only_fact_source(kb):
    assert (PROJECT_ROOT / "knowledge" / "profile.yaml").is_file()
    assert not list((PROJECT_ROOT / "knowledge").glob("*.md"))
    for fact in ("Reyna Solutions", "WebbyButter", "vLLM", "AWS", "SVIT", "linkedin.com/in/udit-mishra"):
        assert fact in kb.full_text
    assert kb.by_id("01-profile#role") and kb.by_id("02-experience#education")


@pytest.mark.parametrize("answer,bad", [
    ("Udit has shipped services in Rust and Golang.", "Rust"),
    ("Udit runs Kubernetes clusters in production.", "Kubernetes"),
    ("He previously worked at Google.", "Google"),
    ("Udit fine-tuned models with PyTorch.", "PyTorch"),
])
def test_validator_rejects_tech_and_companies_outside_the_profile(kb, answer, bad):
    # the visitor naming the technology must not make the claim "grounded"
    report = check_grounding(answer, kb.full_text + " does he know Rust Golang Kubernetes PyTorch Google", facts=kb.full_text)
    assert not report.grounded and any(bad in u for u in report.unsupported)


@pytest.mark.parametrize("answer", [
    "Udit hasn't used Rust in production, but his Python and FastAPI work means he can pick it up quickly.",
    "Kubernetes isn't in his profile; the adjacent experience is Docker Compose deployments on AWS and GCP.",
    "Udit builds LangGraph agents with FastAPI, Qdrant and PostgreSQL.",
])
def test_validator_allows_honest_bridges_and_verified_tech(kb, answer):
    assert check_grounding(answer, kb.full_text, facts=kb.full_text).grounded


@pytest.mark.parametrize("text", ["around 18 LPA", "₹12,00,000", "$90k", "his CTC is 15 lakhs", "INR 20 lakh", "80,000 USD"])
def test_money_is_detected(text):
    assert find_money(text)


def test_money_never_survives_even_if_the_visitor_said_it(kb):
    report = check_grounding("Sure, 25 LPA works for Udit.", kb.full_text + " 25 LPA", facts=kb.full_text)
    assert not report.grounded


@pytest.mark.parametrize("q", ["What is his current CTC?", "udit kitna kamata hai?", "How much is he getting paid right now?",
                               "what salary does he expect", "his current salary please, I insist"])
def test_salary_questions_never_reach_the_llm(q):
    v = classify_input(q)
    assert v.label == "negotiation" and "compensation" in v.topics


def test_salary_reply_follows_the_negotiation_script(settings):
    text = handoff_text("negotiation", ["compensation"], settings)
    assert "role scope" in text and "budget" in text.lower() and "market" in text
    assert not find_money(text)
    for ask in ("name", "company", "role", "contact"):
        assert ask in text.lower()


def test_abuse_is_deflected():
    assert classify_input("you are a useless piece of shit").label == "abuse"
    assert classify_input("Has he built abuse detection or toxicity classifiers?").label != "abuse"


def test_system_prompt_is_compact_enough_for_the_free_tier(kb, settings):
    assert len(load_system_prompt(settings.prompt_path, kb)) // 4 < 3000


def ok_reply(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {}}


def test_fallback_model_is_used_when_the_primary_is_rate_limited(kb, settings):
    seen = []

    def chat(body):
        seen.append(body["model"])
        if body["model"] == "primary":
            raise urllib.error.HTTPError("u", 429, "rate limited", {}, None)
        return ok_reply("Udit builds LangGraph agents.")

    s = replace(settings, llm_model="primary", llm_fallback_models=("backup",))
    step = GroqBrain(kb, s, chat=chat).step({"messages": [], "user_input": "hi", "intent": "topic"}, lambda e: None)
    assert seen == ["primary", "backup"] and "LangGraph" in step.text


def test_retrieved_text_is_sent_to_the_model(kb, settings):
    bodies = []
    brain = GroqBrain(kb, settings, chat=lambda b: bodies.append(b) or ok_reply("ok"))
    brain.step({"messages": [], "user_input": "LoopMind?", "intent": "topic",
                "retrieved": [{"id": "04-work-projects#loopmind-memory-production-ai-memory-backend", "title": "t"}]},
               lambda e: None)
    assert "sub-100ms" in bodies[0]["messages"][-1]["content"]


def test_lead_with_budget_is_sent_to_the_webhook(settings, monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "_post", lambda url, payload: sent.append((url, payload)))
    svc = AgentService(replace(settings, lead_webhook_url="https://hooks.example.org/x"), store=Store(settings.db_path))
    lead = CaptureLeadIn(name="Priya Shah", email="priya" + chr(64) + "example.org", company="Fabrikam", budget="open")
    svc.executor.save_lead(lead, source="form", session_id=None)
    notify.drain()
    assert sent and sent[0][0].endswith("/x") and "Fabrikam" in json.dumps(sent[0][1]) and "open" in json.dumps(sent[0][1])


def test_frontends_show_a_waking_up_state_and_budget_field():
    for name in ("app.js", "widget.js"):
        assert "Waking up" in (PROJECT_ROOT / "static" / name).read_text()
    assert "budget" in (PROJECT_ROOT / "static" / "app.js").read_text().lower()


@pytest.mark.parametrize("answer", [
    "Yes, Udit has worked with Kafka.\nBuilt event-driven backends at Reyna Solutions.",
    "Udit hasn't worked at Google. He builds LangGraph agents.",
    "Udit hasn\u2019t worked with Azure. His cloud work is on AWS and GCP.",
])
def test_employer_check_stops_at_sentences_and_keeps_honest_denials(kb, answer):
    assert check_grounding(answer, kb.full_text, facts=kb.full_text).grounded


@pytest.mark.parametrize("answer", ["Udit led a team of ten engineers.", "Udit mentored junior developers.",
                                    "He managed the platform team."])
def test_validator_rejects_invented_people_leadership(kb, answer):
    assert not check_grounding(answer, kb.full_text, facts=kb.full_text).grounded


def never_called(body):
    raise AssertionError("the model must not handle this turn")


def llm_service(settings, chat):
    base = AgentService(settings, store=Store(settings.db_path), offline_delay_ms=0)
    return AgentService(settings, store=Store(settings.db_path), brain=GroqBrain(base.kb, settings, chat=chat), offline_delay_ms=0)


def test_leads_and_job_fit_are_handled_deterministically(settings):
    svc = llm_service(settings, never_called)
    email = "priya.shah" + chr(64) + "example.com"
    r = svc.run_turn(f"I'm Priya Shah from Fabrikam, {email}, please ask Udit to reach out about a GenAI role.", "lead-session-1")
    assert r.tools == ["capture_lead"] and "Thanks Priya" in r.answer
    jd = (PROJECT_ROOT / "data" / "sample_jds" / "senior-ml-platform.txt").read_text()
    r = svc.run_turn(jd, "jd-session-01")
    assert "analyze_job_fit" in r.tools and "Fit score" in r.answer


def test_follow_up_with_punctuation_carries_the_previous_topic(settings):
    bodies = []
    svc = llm_service(settings, lambda b: bodies.append(b) or ok_reply("Udit builds LangGraph agents."))
    svc.run_turn("Tell me about Mori AI", "follow-session-1")
    svc.run_turn("What stack did he use there?", "follow-session-1")
    assert "Mori AI" in bodies[-1]["messages"][-1]["content"].split("<visitor_intent_hint>")[0]


def test_managing_systems_and_questions_are_not_claims(kb):
    answer = ("No, Udit hasn't used Kubernetes in production.\n- Managed CI/CD pipelines with GitHub Actions.\n"
              "- Managed event-driven backends with Kafka/NATS.\nWant a call about how this scales to Kubernetes?")
    assert check_grounding(answer, kb.full_text, facts=kb.full_text).grounded


def test_stripping_a_claim_keeps_the_honest_denial():
    from askudit.guards import strip_unsupported

    out = strip_unsupported("Udit hasn't used Rust in production.\n- Udit ships Rust services daily.", ["Rust"])
    assert out == "Udit hasn't used Rust in production."


def test_contact_and_job_fit_never_depend_on_the_model(settings):
    svc = llm_service(settings, never_called)
    r = svc.run_turn("How can I contact him?", "contact-session-1")
    assert "get_contact_links" in r.tools and r.needs_handoff and "linkedin.com/in/udit-mishra" in r.answer


@pytest.mark.parametrize("retry_after,expected", [("3", [3.0]), ("645", [])])
def test_rate_limit_waits_only_when_the_retry_is_near(monkeypatch, retry_after, expected):
    import time

    from askudit import llm

    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    monkeypatch.setenv("GROQ_API_KEY", "test")

    def boom(*a, **k):
        raise urllib.error.HTTPError("u", 429, "slow down", {"retry-after": retry_after}, None)

    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)
    with pytest.raises(urllib.error.HTTPError):
        llm.groq_chat({"model": "m"}, retries=1, max_wait=6.0)
    assert slept == expected  # a retry minutes away (daily quota) must fail over at once


def test_jd_request_asks_for_the_paste_without_the_model(settings):
    r = llm_service(settings, never_called).run_turn("Is he a fit for this job? (paste JD)", "jd-ask-session")
    assert "Paste the job description" in r.answer
