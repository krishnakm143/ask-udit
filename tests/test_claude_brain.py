"""ClaudeBrain against a fake Anthropic client: request shape, streaming, tool loop, refusal handling."""
from types import SimpleNamespace as NS

from askudit.brain import ClaudeBrain
from askudit.service import AgentService
from askudit.store import Store


class Block(NS):
    def model_dump(self, **_):
        return {k: v for k, v in vars(self).items()}


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for b in self.message.content:
            if b.type == "text":
                yield NS(type="content_block_delta", delta=NS(type="text_delta", text=b.text))
            elif b.type == "tool_use":
                yield NS(type="content_block_start", content_block=NS(type="tool_use", name=b.name))

    def get_final_message(self):
        return self.message


class FakeClient:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.requests = []
        self.messages = NS(stream=self._stream, create=self._create)

    def _stream(self, **kw):
        self.requests.append(kw)
        return FakeStream(self.scripted.pop(0))

    def _create(self, **kw):
        self.requests.append(kw)
        return self.scripted.pop(0)


def msg(blocks, stop="end_turn"):
    return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                                                          cache_creation_input_tokens=0))


def make(settings, scripted):
    client = FakeClient(scripted)
    svc = AgentService(settings, store=Store(settings.db_path), offline_delay_ms=0)
    brain = ClaudeBrain(svc.kb, settings, client=client)
    svc2 = AgentService(settings, store=Store(settings.db_path), brain=brain, offline_delay_ms=0)
    return svc2, client


def test_tool_loop_request_shape_and_streaming(settings):
    svc, client = make(settings, [
        msg([Block(type="tool_use", id="tu_1", name="get_project", input={"name": "Mori AI"})], stop="tool_use"),
        msg([Block(type="text", text="Udit owns the LangGraph agent runtime for Mori AI at Reyna Solutions.")]),
    ])
    events = list(svc.stream_turn("Tell me about Mori AI", "claude-session-1"))
    done = events[-1]
    assert done["tools"] == ["get_project"] and "Mori AI" in done["answer"] and done["mode"] == "llm"
    assert any(e["type"] == "token" for e in events)
    first, second = client.requests
    # cache-friendly, model-compatible request: cached system block, effort, auto tool choice, no sampling/thinking params
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["output_config"] == {"effort": "low"} and first["tool_choice"] == {"type": "auto"}
    assert first["model"] == "claude-opus-5-5" and first["max_tokens"] == 4096
    assert not {"thinking", "temperature", "top_p", "top_k"} & set(first)
    assert first["system"] == second["system"] and first["tools"] == second["tools"]  # byte-stable prefix
    # full assistant content then a tool_result turn were appended for the second call
    assert second["messages"][-2]["role"] == "assistant" and second["messages"][-2]["content"][0]["type"] == "tool_use"
    tr = second["messages"][-1]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "tu_1"


def test_refusal_is_handled_gracefully(settings):
    svc, _ = make(settings, [msg([], stop="refusal")])
    r = svc.run_turn("Tell me about his RAG experience", "claude-session-2")
    assert "not able to help with that" in r.answer and r.tools == []


def test_invalid_tool_input_returns_error_result_to_model(settings):
    svc, client = make(settings, [
        msg([Block(type="tool_use", id="tu_9", name="capture_lead", input={"name": "X", "email": "bad"})], stop="tool_use"),
        msg([Block(type="text", text="That email doesn't look right. Could you double-check it?")]),
    ])
    svc.run_turn("Please pass my details on", "claude-session-3")
    tr = client.requests[1]["messages"][-1]["content"][0]
    assert tr.get("is_error") is True and "invalid tool input" in tr["content"]
    assert svc.store.leads() == []
