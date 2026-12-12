"""The 'agent' node's reasoning engines.

ClaudeBrain  - Anthropic Messages API, streamed, with client tools (manual loop is driven by the LangGraph edges).
OfflineBrain - deterministic intent router + retrieval-grounded composer, streamed word by word.
Both return the same BrainStep so the graph does not care which one ran.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .guards import EMAIL_RE, LeakDetector, protected_prompt_text
from .knowledge import KnowledgeBase
from .offline import Composer
from .tools import anthropic_tool_definitions

log = logging.getLogger("askudit.brain")
Writer = Callable[[dict], None]


@dataclass
class BrainStep:
    text: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # {"id","name","input"}
    assistant_content: list[dict] | None = None  # raw content blocks (Claude) for the tool loop
    stop_reason: str = "end_turn"
    source_ids: list[str] = field(default_factory=list)
    needs_handoff: bool = False
    usage: dict = field(default_factory=dict)


class BrainError(RuntimeError):
    """Raised when the LLM is unreachable; the graph degrades to the offline brain for that turn."""


def load_system_prompt(path: Path, kb: KnowledgeBase) -> str:
    """System prompt + full knowledge overview. Byte-stable across requests (no timestamps) for prompt caching."""
    base = path.read_text(encoding="utf-8").strip()
    return f"{base}\n\n# Udit's profile (the ONLY source of facts about Udit)\n\n{kb.core_overview()}\n"


def leak_detector(settings: Settings) -> LeakDetector:
    try:
        return LeakDetector(protected_prompt_text(settings.prompt_path.read_text(encoding="utf-8")))
    except OSError:
        return LeakDetector("")


def stream_words(text: str, writer: Writer, delay_ms: int = 0) -> None:
    for piece in re.findall(r"\S+\s*|\s+", text):
        writer({"type": "token", "text": piece})
        if delay_ms:
            time.sleep(delay_ms / 1000)


# ----------------------------------------------------------------------------- offline

TOOL_INTENTS = {"jd_fit", "role_recs", "contact", "lead_details", "project"}


def parse_lead(text: str) -> dict:
    email = EMAIL_RE.search(text)
    name = re.search(r"\b(?i:i am|i'm|my name is|this is|name\s*[:=])\s*([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)", text)
    company = re.search(r"\b(?i:from|at|with|company\s*[:=])\s+([A-Z][\w&.-]+(?:\s+[A-Z][\w&.-]+)?)", text)
    role = re.search(r"\b(?:i'm an?|i am an?|as an?|role\s*[:=])\s+([a-zA-Z ]{3,40}?)(?=\s+(?:at|from|with)\b|[,.;]|$)", text, re.I)
    out = {"email": email.group(0) if email else None, "name": name.group(1) if name else None}
    if company:
        out["company"] = company.group(1)
    if role:
        out["role"] = role.group(1).strip()
    return out


class OfflineBrain:
    name = "offline"

    def __init__(self, kb: KnowledgeBase, settings: Settings, delay_ms: int | None = None):
        self.composer = Composer(kb, settings)
        self.settings = settings
        self.delay_ms = settings.offline_stream_delay_ms if delay_ms is None else delay_ms

    def plan_tools(self, state: dict) -> list[dict]:
        intent, text = state.get("intent"), state.get("user_input", "")
        if intent in {"jd_fit", "role_recs"}:
            return [{"id": "offline_fit", "name": "analyze_job_fit", "input": {"job_description": text[:12000]}}]
        if intent == "contact":
            return [{"id": "offline_links", "name": "get_contact_links", "input": {}},
                    {"id": "offline_call", "name": "suggest_call", "input": {}}]
        if intent == "project" and state.get("project_hint"):
            return [{"id": "offline_project", "name": "get_project", "input": {"name": state["project_hint"]}}]
        if intent == "lead_details":
            lead = parse_lead(text)
            if lead.get("name") and lead.get("email"):
                args = {k: v for k, v in lead.items() if v}
                args["message"] = state.get("redacted_input", "")[:2000] or None
                return [{"id": "offline_lead", "name": "capture_lead", "input": args}]
        return []

    def step(self, state: dict, writer: Writer) -> BrainStep:
        if not state.get("tool_results") and state.get("intent") in TOOL_INTENTS:
            calls = self.plan_tools(state)
            if calls:
                return BrainStep(tool_calls=calls, stop_reason="tool_use")
        composed = self.compose(state)
        stream_words(composed.text, writer, self.delay_ms)
        return BrainStep(text=composed.text, source_ids=composed.source_ids, needs_handoff=composed.needs_handoff)

    def compose(self, state: dict):
        ids = [r["id"] for r in state.get("retrieved", [])]
        return self.composer.compose(state.get("intent") or "topic", state.get("query") or state.get("user_input", ""), ids,
                                     state.get("tool_results", []))

    def regenerate(self, state: dict, issues: list[str]) -> str | None:
        return None  # offline answers are extractive; the output guard strips instead


# ----------------------------------------------------------------------------- Claude

class ClaudeBrain:
    name = "llm"

    def __init__(self, kb: KnowledgeBase, settings: Settings, client=None):
        self.settings = settings
        self.kb = kb
        self.system_text = load_system_prompt(settings.prompt_path, kb)
        self.leak = leak_detector(settings)
        self.tools = anthropic_tool_definitions()
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=settings.llm_timeout_s, max_retries=settings.llm_max_retries)
        self.client = client

    def system_blocks(self) -> list[dict]:
        return [{"type": "text", "text": self.system_text, "cache_control": {"type": "ephemeral"}}]

    def build_messages(self, state: dict) -> list[dict]:
        msgs: list[dict] = []
        for m in state.get("messages", []):
            if m["role"] in {"user", "assistant"} and m.get("content"):
                if msgs and msgs[-1]["role"] == m["role"]:
                    msgs[-1]["content"] += "\n\n" + m["content"]
                else:
                    msgs.append({"role": m["role"], "content": m["content"]})
        if msgs and msgs[0]["role"] == "assistant":
            msgs.insert(0, {"role": "user", "content": "(conversation start)"})
        context = []
        if state.get("summary"):
            context.append(f"<earlier_conversation_summary>{state['summary']}</earlier_conversation_summary>")
        retrieved = state.get("retrieved", [])
        if retrieved:
            blocks = []
            for r in retrieved[:4]:
                chunk = self.kb.by_id(r["id"]) if self.kb else None
                blocks.append(f"[{r['id']}] {r['title']}" + (f": {chunk.text[:700]}" if chunk else ""))
            context.append("<retrieved_for_this_question>\n" + "\n".join(blocks) + "\n</retrieved_for_this_question>")
        context.append(f"<visitor_intent_hint>{state.get('intent', 'topic')}</visitor_intent_hint>")
        user_block = "\n".join(context) + "\n\n" + state.get("user_input", "")
        if msgs and msgs[-1]["role"] == "user":
            msgs[-1]["content"] += "\n\n" + user_block
        else:
            msgs.append({"role": "user", "content": user_block})
        msgs.extend(state.get("llm_messages", []))
        return msgs

    def _request_kwargs(self, state: dict) -> dict:
        return dict(
            model=self.settings.llm_model,
            max_tokens=self.settings.llm_max_tokens,
            system=self.system_blocks(),
            tools=self.tools,
            tool_choice={"type": "auto"},
            output_config={"effort": self.settings.llm_effort},
            messages=self.build_messages(state),
        )

    def step(self, state: dict, writer: Writer) -> BrainStep:
        import anthropic

        try:
            text_parts: list[str] = []
            sent, checked, muted = 0, 0, False
            with self.client.messages.stream(**self._request_kwargs(state)) as stream:
                for event in stream:
                    if event.type == "content_block_delta" and getattr(event.delta, "type", "") == "text_delta":
                        text_parts.append(event.delta.text)
                        sent += len(event.delta.text)
                        if not muted and sent - checked >= 160:  # re-check the draft every ~160 chars, not every token
                            checked, muted = sent, self.leak.leaked("".join(text_parts))
                        if not muted:  # once the draft echoes the system prompt, stop streaming; output_guard replaces it
                            writer({"type": "token", "text": event.delta.text})
                    elif event.type == "content_block_start" and getattr(event.content_block, "type", "") == "tool_use":
                        writer({"type": "tool", "status": "planned", "name": event.content_block.name})
                final = stream.get_final_message()
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APITimeoutError) as exc:
            raise BrainError(f"LLM unavailable: {type(exc).__name__}") from exc
        except anthropic.APIStatusError as exc:
            raise BrainError(f"LLM request rejected: {exc.status_code}") from exc

        usage = {}
        if getattr(final, "usage", None):
            u = final.usage
            usage = {k: getattr(u, k, None) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
        if final.stop_reason == "refusal":
            msg = ("I'm not able to help with that one. I'm happy to answer questions about Udit's experience, projects "
                   "or fit for a role, or pass a message to him.")
            writer({"type": "replace", "text": msg})
            return BrainStep(text=msg, stop_reason="refusal", usage=usage)
        tool_calls = [
            {"id": b.id, "name": b.name, "input": b.input} for b in final.content if b.type == "tool_use"
        ]
        if final.stop_reason == "max_tokens" and tool_calls:
            tool_calls = []  # a truncated tool call is never executed
        content = [b.model_dump(mode="json", exclude_none=True) for b in final.content]
        return BrainStep(
            text="".join(text_parts) or "".join(b.text for b in final.content if b.type == "text"),
            tool_calls=tool_calls,
            assistant_content=content,
            stop_reason=final.stop_reason or "end_turn",
            usage=usage,
        )

    def regenerate(self, state: dict, issues: list[str]) -> str | None:
        """One non-streamed retry when the output guard finds claims that are not in the knowledge base."""
        import anthropic

        kwargs = self._request_kwargs(state)
        kwargs["messages"] = kwargs["messages"] + [
            {"role": "assistant", "content": state.get("answer", "") or "(draft)"},
            {"role": "user", "content": (
                "Internal check: your draft contained claims not supported by the knowledge base: "
                f"{', '.join(issues)}. Rewrite the answer for the visitor using only knowledge-base facts, "
                "third person about Udit. Reply with the rewritten answer only."
            )},
        ]
        kwargs.pop("tool_choice", None)
        kwargs["tool_choice"] = {"type": "none"}
        try:
            resp = self.client.messages.create(**kwargs)
        except anthropic.APIError as exc:
            log.warning("regenerate failed: %s", exc)
            return None
        if resp.stop_reason == "refusal":
            return None
        return "".join(b.text for b in resp.content if b.type == "text").strip() or None


# ----------------------------------------------------------------------------- Groq (free tier, demos)

class GroqBrain(ClaudeBrain):
    """Same prompts, tools and tool loop as ClaudeBrain, over Groq's OpenAI-compatible chat API.

    The graph keeps its transcript in Anthropic block form (`tool_use` / `tool_result`); this class translates
    to OpenAI messages on the way out and back to blocks on the way in, so graph.py is provider-agnostic.
    Replies are requested non-streamed and replayed word by word (Groq is fast; tool calls arrive whole).
    """

    name = "llm"

    def __init__(self, kb: KnowledgeBase, settings: Settings, chat=None):
        from .llm import groq_chat

        self.settings = settings
        self.kb = kb
        self.system_text = load_system_prompt(settings.prompt_path, kb)
        self.leak = leak_detector(settings)
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["input_schema"]}}
                      for t in anthropic_tool_definitions()]
        self.chat = chat or (lambda body: groq_chat(body, retries=self._retries(body["model"]), timeout=settings.llm_timeout_s,
                                                     max_wait=settings.llm_max_wait_s))

    def _models(self) -> list[str]:
        return list(dict.fromkeys([self.settings.llm_model, *self.settings.llm_fallback_models]))

    def _retries(self, model: str) -> int:
        # fail over immediately while another model is left; only the last one waits out a rate limit
        return self.settings.llm_max_retries if model == self._models()[-1] else 0

    def _complete(self, body: dict) -> dict:
        models = self._models()
        for model in models:
            attempt = {k: v for k, v in body.items() if k not in ("reasoning_effort", "reasoning_format")}
            attempt["model"] = model
            if model.startswith("openai/gpt-oss"):
                effort = self.settings.llm_effort
                attempt["reasoning_effort"] = effort if effort in {"low", "medium", "high"} else "low"
            elif model.startswith("qwen/"):
                attempt["reasoning_format"] = "hidden"
            try:
                return self.chat(attempt)
            except Exception as exc:
                if model == models[-1]:
                    raise
                log.warning("model %s failed (%s); trying the next one", model, type(exc).__name__)
        raise RuntimeError("unreachable")

    @staticmethod
    def to_openai(system: str, msgs: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in msgs:
            content = m["content"]
            if isinstance(content, str):
                out.append({"role": m["role"], "content": content})
                continue
            texts = [b.get("text", "") for b in content if b.get("type") == "text"]
            if m["role"] == "assistant":
                calls = [{"id": b["id"], "type": "function",
                          "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                         for b in content if b.get("type") == "tool_use"]
                msg: dict = {"role": "assistant", "content": "".join(texts) or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:
                for b in content:
                    if b.get("type") == "tool_result":
                        c = b.get("content")
                        out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                    "content": c if isinstance(c, str) else json.dumps(c, default=str)})
                if any(texts):
                    out.append({"role": "user", "content": "\n".join(texts)})
        return out

    def _body(self, state: dict, messages: list[dict] | None = None, tools: bool = True) -> dict:
        body = {
            "model": self.settings.llm_model,
            "messages": messages or self.to_openai(self.system_text, self.build_messages(state)),
            "max_completion_tokens": self.settings.llm_max_tokens,
            "temperature": 0.1,
        }
        if tools:
            body["tools"], body["tool_choice"] = self.tools, "auto"
        return body

    def step(self, state: dict, writer: Writer) -> BrainStep:
        try:
            data = self._complete(self._body(state))
        except Exception as exc:  # urllib HTTPError/URLError/timeouts -> the graph falls back to the offline brain
            raise BrainError(f"LLM unavailable: {type(exc).__name__}") from exc
        try:
            choice = data["choices"][0]
            msg = choice.get("message") or {}
        except (KeyError, IndexError, TypeError, AttributeError) as exc:  # an error body or an empty reply with HTTP 200
            raise BrainError(f"LLM reply malformed: {type(exc).__name__}") from exc
        finish = choice.get("finish_reason") or "stop"
        u = data.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}
        tool_calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                continue  # a malformed tool call is never executed
            tool_calls.append({"id": c["id"], "name": c["function"]["name"], "input": args})
        if finish == "length":
            tool_calls = []  # a truncated tool call is never executed
        text = msg.get("content") or ""
        if text and not self.leak.leaked(text):  # a leaked draft is never replayed; output_guard swaps it out
            stream_words(text, writer)
        for c in tool_calls:
            writer({"type": "tool", "status": "planned", "name": c["name"]})
        content = ([{"type": "text", "text": text}] if text else []) + [
            {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]} for c in tool_calls]
        return BrainStep(text=text, tool_calls=tool_calls, assistant_content=content,
                         stop_reason="tool_use" if tool_calls else ("max_tokens" if finish == "length" else "end_turn"),
                         usage=usage)

    def regenerate(self, state: dict, issues: list[str]) -> str | None:
        messages = self.to_openai(self.system_text, self.build_messages(state)) + [
            {"role": "assistant", "content": state.get("answer", "") or "(draft)"},
            {"role": "user", "content": (
                "Internal check: your draft contained claims not supported by the knowledge base: "
                f"{', '.join(issues)}. Rewrite the answer for the visitor using only knowledge-base facts, "
                "third person about Udit. Reply with the rewritten answer only."
            )},
        ]
        try:
            data = self._complete(self._body(state, messages=messages, tools=False))
            return ((data["choices"][0].get("message") or {}).get("content") or "").strip() or None
        except Exception as exc:
            log.warning("regenerate failed: %s", exc)
            return None
