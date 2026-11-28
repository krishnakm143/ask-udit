"""GroqBrain against a fake OpenAI-compatible endpoint: message translation, tool loop, failure fallback."""
import json
import urllib.error

from askudit.brain import GroqBrain
from askudit.service import AgentService
from askudit.store import Store


def reply(text=None, calls=None, finish="stop"):
    msg = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = [{"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, n, a in calls]
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}


class FakeChat:
    def __init__(self, scripted):
        self.scripted, self.bodies = list(scripted), []

    def __call__(self, body):
        self.bodies.append(json.loads(json.dumps(body)))  # snapshot: the caller may mutate lists later
        item = self.scripted.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make(settings, scripted):
    chat = FakeChat(scripted)
    svc = AgentService(settings, store=Store(settings.db_path), offline_delay_ms=0)
    brain = GroqBrain(svc.kb, settings, chat=chat)
    return AgentService(settings, store=Store(settings.db_path), brain=brain, offline_delay_ms=0), chat


def test_tool_loop_translates_both_directions(settings):
    svc, chat = make(settings, [
        reply(calls=[("call_1", "get_project", {"name": "Mori AI"})], finish="tool_calls"),
        reply("Udit owns the LangGraph agent runtime for Mori AI at Reyna Solutions."),
    ])
    done = list(svc.stream_turn("Tell me about Mori AI", "groq-session-1"))[-1]
    assert done["tools"] == ["get_project"] and "Mori AI" in done["answer"] and done["mode"] == "llm"
    first, second = chat.bodies
    assert first["messages"][0]["role"] == "system" and first["tools"][0]["type"] == "function"
    assert {t["function"]["name"] for t in first["tools"]} >= {"get_project", "search_knowledge"}
    # second request carries the assistant tool call and the tool result in OpenAI form
    roles = [m["role"] for m in second["messages"]]
    assert roles[-2:] == ["assistant", "tool"]
    assert second["messages"][-2]["tool_calls"][0]["function"]["name"] == "get_project"
    assert second["messages"][-1]["tool_call_id"] == "call_1" and "Mori" in second["messages"][-1]["content"]


def test_malformed_and_truncated_tool_calls_are_not_executed(settings):
    svc, chat = make(settings, [reply(calls=[("c1", "get_project", {"name": "x"})], finish="length")])
    brain = svc.brain
    step = brain.step({"messages": [], "user_input": "hi", "intent": "topic"}, lambda e: None)
    assert step.tool_calls == [] and step.stop_reason == "max_tokens"
    bad = reply()
    bad["choices"][0]["message"]["tool_calls"] = [{"id": "c2", "type": "function",
                                                   "function": {"name": "get_project", "arguments": "{not json"}}]
    chat.scripted.append(bad)
    assert brain.step({"messages": [], "user_input": "hi", "intent": "topic"}, lambda e: None).tool_calls == []


def test_groq_outage_falls_back_to_offline_answer(settings):
    err = urllib.error.HTTPError("https://api.groq.com", 503, "unavailable", {}, None)
    svc, _ = make(settings, [err, err])
    done = list(svc.stream_turn("What does Udit work on?", "groq-session-2"))[-1]
    assert done["answer"]  # the graph degraded to the offline brain instead of erroring


def test_weak_knowledge_match_still_reaches_the_llm(settings):
    svc, chat = make(settings, [reply("I'm Udit's AI agent. Udit built me with LangGraph.")])
    done = list(svc.stream_turn("who built u ?", "groq-session-3"))[-1]
    assert len(chat.bodies) == 1, "the LLM was never called"
    assert "LangGraph" in done["answer"]


def test_config_names_the_real_provider(settings):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from askudit.api import create_app

    app = create_app(replace(settings, force_offline=False, llm_provider="groq"))
    assert TestClient(app).get("/api/config").json()["provider"] in {"groq", "offline"}
