"""Offline answer composer: retrieval-grounded, templated answers that read like a helpful agent.

Every fact in an offline answer is a sentence lifted from a knowledge-base chunk, labelled with where it
came from, and the chunk id is returned as a source. Nothing is generated, so nothing can be invented.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Settings
from .guards import unlisted_terms
from .jobfit import SKILLS, _alias_re, _evidence
from .knowledge import Chunk, KnowledgeBase
from .retrieval import STOPWORDS, SYNONYMS, tokenize
from .router import extract_company

GENERIC = STOPWORDS | {
    "experience", "work", "worked", "project", "projects", "skill", "skills", "about", "tell", "know", "his", "has",
    "built", "done", "what", "kind", "anything", "something", "things", "thing", "like", "him", "role", "job",
    "good", "great", "best", "really", "actually", "much", "many", "ever", "with", "using", "used", "use", "ai",
}


# Professional work is stronger evidence than a skills list: nudge it up when relevance ties.
PRIOR = {"02-experience": 0.5, "04-work-projects": 0.5, "05-open-source-portfolio": 0.1, "03-skills": -0.2, "01-profile": -0.3}


@dataclass
class Composed:
    text: str
    source_ids: list[str]
    needs_handoff: bool = False


# ----------------------------------------------------------------------------- helpers

def chunk_label(c: Chunk) -> str:
    section = c.meta.get("label") or c.meta.get("section") or c.title
    if c.id.startswith("02-experience") and ":" in section:
        role, rest = section.split(":", 1)
        company = re.split(r",|\(", rest)[0].strip()
        company = re.sub(r"\s+Pvt\.?\s*Ltd\.?$", "", company)
        dates = re.search(r"\(([^)]*\d{4}[^)]*)\)", rest)
        return f"{company} ({role.strip()}{', ' + dates.group(1) if dates else ''})"
    if c.id.startswith("03-skills"):
        return f"Skills · {section}"
    if c.id.startswith("01-profile"):
        return "Profile"
    if c.kind == "project_readme":
        return c.title.split("›", 1)[-1].strip().split(":")[0]
    return re.sub(r"\s*\((?:open source, )?[^)]*\)\s*$", "", section.split(":")[0]).strip()


def _paragraphs(text: str) -> list[str]:
    """Re-join hard-wrapped markdown lines; bullets stay separate."""
    paras: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("- ", "• ")) or not paras or paras[-1].startswith(("- ", "• ")):
            paras.append(stripped)
        else:
            paras[-1] += " " + stripped
    return paras


def units(c: Chunk) -> list[str]:
    """Split a chunk into fact units (bullets or sentences)."""
    out = []
    label = c.meta.get("label")
    for line in _paragraphs(c.text):
        line = line.strip().lstrip("-• ").strip()
        if label and line.startswith(label) and ":" in line[: len(label) + 40]:
            line = line.split(":", 1)[1].strip()
            line = line[:1].upper() + line[1:]
        if not line:
            continue
        for s in re.split(r"(?<=[.;])\s+(?=[A-Z])", line):
            s = s.strip()
            s = s.rstrip(";, ")
            if len(s) > 12:
                out.append(s if s.endswith((".", "!", "?")) else s + ".")
    return out


SHORT_TERMS = {"ml", "ui", "db", "go", "js", "qa", "ci", "cd", "aws", "gcp", "nlp", "llm", "rag", "sql", "api"}


def key_terms(query: str, kb_text_lower: str) -> list[str]:
    # 1-2 letter tokens ("am", "ok") substring-match unrelated KB words and produce intros like "done with am"
    toks = [t for t in tokenize(query) if t not in GENERIC and (len(t) > 2 or t in SHORT_TERMS)]
    expanded = list(toks)
    for t in toks:
        expanded.extend(SYNONYMS.get(t, [])[:2])
    seen, out = set(), []
    for t in expanded:
        if t not in seen and t in kb_text_lower:
            seen.add(t)
            out.append(t)
    return out


def display_term(term: str, kb_text: str) -> str:
    m = re.search(rf"\b{re.escape(term)}\w*", kb_text, re.I)
    if not m:
        return term
    word = m.group(0)
    if term == "rag":
        return "RAG"
    return word if any(ch.isupper() for ch in word[1:]) or word.isupper() else word.lower()


def _bullets(items: list[tuple[str, str]]) -> str:
    return "\n".join(f"- **{label}:** {fact}" for label, fact in items)


# ----------------------------------------------------------------------------- composer

class Composer:
    def __init__(self, kb: KnowledgeBase, settings: Settings):
        self.kb = kb
        self.settings = settings
        self.kb_text = kb.full_text
        self.kb_lower = self.kb_text.lower()

    def chunk(self, cid: str) -> Chunk | None:
        return self.kb.by_id(cid)

    def facts(self, query: str, retrieved_ids: list[str], k: int = 4, prefer_kinds=("kb",)) -> list[tuple[Chunk, str, float]]:
        terms = key_terms(query, self.kb_lower)
        scored: list[tuple[float, int, Chunk, str]] = []
        for ci, c in enumerate(self.kb.chunks):
            bonus = 0.3 if c.id in retrieved_ids else 0.0
            for u in units(c):
                ul = u.lower()
                hits = sum(1 for t in terms if re.search(rf"(?<![a-z]){re.escape(t)}", ul))
                if not terms:
                    hits = 0
                score = hits * 1.5 + (bonus if hits or not terms else 0)
                if c.kind not in prefer_kinds:
                    score -= 0.3
                if hits:
                    score += PRIOR.get(c.id.split("#")[0], 0.0)
                if score > 0:
                    scored.append((score, ci, c, u))
        scored.sort(key=lambda t: (-t[0], t[1]))
        out, used_chunks, used_labels = [], set(), set()
        for score, _, c, u in scored:
            # one fact per chunk/label keeps the answer broad (different roles/projects), not repetitive
            if c.id in used_chunks or chunk_label(c) in used_labels:
                continue
            used_chunks.add(c.id)
            used_labels.add(chunk_label(c))
            out.append((c, u, score))
            if len(out) >= k:
                break
        return out

    # ---------------------------------------------------------------- per-intent answers
    def compose(self, intent: str, query: str, retrieved_ids: list[str], tool_results: list[dict]) -> Composed:
        tr = {r["name"]: r for r in tool_results}
        if intent not in {"jd_fit", "role_recs", "contact", "lead_details", "jd_request"}:
            latest = query.rsplit("\n", 1)[-1]
            if missing := unlisted_terms(latest, self.kb_text):
                return self._gap(missing[:3])
            if re.search(r"\bvllm\b|llm serving", latest, re.I):
                return Composed("Yes: **vLLM** is in Udit's LLM serving skills, alongside LangGraph agents, RAG and FastAPI "
                                "services deployed on AWS and GCP. Want to discuss your serving setup with him?", ["03-skills#llm-serving"])
        handler = getattr(self, f"_{intent}", None)
        if handler is None:
            return self._topic(query, retrieved_ids, tr)
        return handler(query, retrieved_ids, tr)

    def _gap(self, missing: list[str]) -> Composed:
        names = ", ".join(missing)
        return Composed(
            f"{names}: not part of Udit's verified work, so I won't claim it. His adjacent strength is production Python: "
            "LangGraph agents, RAG pipelines, FastAPI services and Docker deployments on AWS and GCP, which is how he ramps "
            "up quickly on new tools. Want a short call with him to discuss your stack?",
            ["01-profile#summary"], needs_handoff=True,
        )

    # follow-up questions ("what about it in production?") are composed from the topic-augmented query

    def _greeting(self, q, ids, tr) -> Composed:
        return Composed(
            "Hi! I'm Udit's AI agent. I can walk you through his experience as a Generative AI Engineer, the LangGraph "
            "agents and RAG systems he has shipped, or check how well he fits a role you're hiring for. What would you like to know?",
            ["01-profile#role"],
        )

    def _identity(self, q, ids, tr) -> Composed:
        return Composed(
            "I'm **Udit's AI agent**, an AI assistant that answers questions about Udit Mishra on his behalf. I'm not Udit "
            "himself, and everything I say comes from a knowledge base written from his resume and projects. If you'd like "
            "to talk to him directly, I can pass your message on or share a booking link.",
            ["01-profile#role"],
        )

    def _thanks(self, q, ids, tr) -> Composed:
        return Composed("You're welcome! If anything else would help, ask about a specific project, paste a job description "
                        "for a fit check, or ask how to reach Udit.", [])

    def _goodbye(self, q, ids, tr) -> Composed:
        return Composed("Thanks for stopping by. If you'd like to talk to Udit himself later, ask me for his contact links "
                        "or leave a message any time.", [])

    def _ack(self, q, ids, tr) -> Composed:
        return Composed("Happy to keep going. I can go deeper on one of his projects, check his fit against a job description "
                        "you paste, or share how to reach Udit. What would help most?", [])

    def _unclear(self, q, ids, tr) -> Composed:
        return Composed("Sorry, I didn't catch that. Could you rephrase? For example: *What has Udit built with LangGraph?*, "
                        "*Tell me about his RAG experience*, or paste a job description for a fit check.", [])

    def _non_english(self, q, ids, tr) -> Composed:
        return Composed("I can answer best in English. Try, for example: *How many years of experience does Udit have?* "
                        "or *What has he built with LangGraph?*", [])

    def _weakness(self, q, ids, tr) -> Composed:
        return Composed("That's a question for Udit himself: I only report what his knowledge base verifies, and it holds no "
                        "self-assessment. For an evidence-based view, paste a job description and I'll show where he matches "
                        "and which requirements his profile doesn't cover.", [])

    def _summary(self, q, ids, tr) -> Composed:
        return Composed(
            "Udit Mishra is a Generative AI Engineer with about 3 years of hands-on industry experience shipping production "
            "LLM and ML systems. Highlights:\n"
            + _bullets([
                ("Now", "AI Engineer at Reyna Solutions, owning the LangGraph agent runtime, MCP tool layer and memory for Mori AI."),
                ("Before", "Built multi-agent LangGraph/LangChain pipelines across 7+ model providers at WebbyButter, for clients like Evenuefy and PharmaSuper.ai."),
                ("Stack", "RAG with Qdrant, FAISS and pgvector; FastAPI, PostgreSQL, Redis, Neo4j and Docker."),
                ("Open source", "Built the Ai_Gateway SDK for multi-provider fallback routing and quality scoring."),
            ])
            + "\n\nWant me to check his fit for a specific role?",
            ["01-profile#summary", "02-experience#ai-engineer-reyna-solutions-vadodara-oct-2026-pr",
             "02-experience#artificial-intelligence-engineer-webbybutter-tec", "04-work-projects#ai-gateway-open-source"],
        )

    def _experience(self, q, ids, tr) -> Composed:
        roles = [c for c in self.kb.chunks if c.id.startswith("02-experience") and "path" in c.meta and len(c.meta["path"]) > 1]
        items = []
        for c in roles:
            first = units(c)[0] if units(c) else ""
            items.append((chunk_label(c), first))
        text = (
            "Udit has about 3 years of hands-on industry experience (since Aug 2023, plus a 2023 internship). His roles, most recent first:\n"
            + _bullets(items)
            + "\n\nI can go deeper on any of these, or on the projects he delivered there."
        )
        return Composed(text, [c.id for c in roles])

    def _years(self, q, ids, tr) -> Composed:
        return Composed(
            "Udit has **about 3 years** of hands-on industry experience building and deploying production ML and LLM systems: "
            "since Aug 2023 at WebbyButter Technologies (Software Engineer, then Artificial Intelligence Engineer) and now as an "
            "AI Engineer at Reyna Solutions, plus a May–Jun 2023 frontend internship. Want a quick rundown of what he shipped in that time?",
            ["01-profile#experience", "02-experience#ai-engineer-reyna-solutions-vadodara-oct-2026-pr"],
        )

    def _education(self, q, ids, tr) -> Composed:
        edu = self.chunk("02-experience#education")
        cert = self.chunk("02-experience#certifications")
        ql = q.lower()
        lead = "Here's Udit's education:"
        for degree in ("phd", "doctorate", "b.tech", "btech", "m.tech", "mtech", "mba", "ms ", "m.s."):
            if degree in ql:
                lead = f"I don't have any record of a {degree.strip().upper().replace('.', '')} for Udit. His education is:"
                break
        inst = re.search(r"\b(?:go to|went to|attend(?:ed)?|stud(?:y|ied) at|graduated? from|degree from)\s+(?:the\s+)?([A-Z][\w&.-]*(?:\s+[A-Z][\w&.-]*){0,3})", q)
        if inst and lead == "Here's Udit's education:":
            name = inst.group(1).strip(" ?.!")
            edu_text, cert_text = (edu.text if edu else "").lower(), (cert.text if cert else "").lower()
            if name.lower() in cert_text and name.lower() not in edu_text:
                lead = f"{name} appears in Udit's certifications, not his degrees. The full picture:"
            elif name.lower() not in edu_text:
                lead = f"I don't have any record of Udit studying at {name}. His education is:"
        items = [("Degree", u.rstrip(".") + ".") for u in units(edu)] if edu else []
        items += [("Certification", u.rstrip(".") + ".") for u in units(cert)] if cert else []
        return Composed(f"{lead}\n" + _bullets(items), [c.id for c in (edu, cert) if c])

    def _location(self, q, ids, tr) -> Composed:
        return Composed(
            "Udit is based in **Vadodara, Gujarat, India**. Questions about relocation or work arrangements are best discussed "
            "with him directly, and I'm happy to pass your message on.",
            ["01-profile#location"],
            needs_handoff=False,
        )

    def _looking_for(self, q, ids, tr) -> Composed:
        return Composed(
            "Udit is interested in roles in **Generative AI / LLM engineering, AI agents, RAG and applied ML**. For specifics like "
            "start dates, notice period or compensation, it's best to talk to him directly. Want me to pass your details on, or "
            "check how a particular role matches his experience?",
            ["01-profile#what-he-is-looking-for-agent-must-not-invent-bey"],
        )

    def _skills(self, q, ids, tr) -> Composed:
        chunks = [c for c in self.kb.chunks if c.id.startswith("03-skills")]
        items = [(c.meta.get("label", c.title), c.text.split(":", 1)[-1].strip().rstrip(".") + ".") for c in chunks]
        return Composed(
            "Udit's core stack, grouped:\n" + _bullets(items) + "\n\nAsk me about any of these and I'll point to where he used it.",
            [c.id for c in chunks],
        )

    def _open_source(self, q, ids, tr) -> Composed:
        oss = [c for c in self.kb.chunks if c.id.startswith("05-open-source") and c.meta.get("dir") and c.meta["dir"] != "ask-udit"]
        items = [(c.meta["label"], c.text.split(":", 1)[-1].strip().rstrip(".") + ".") for c in oss[:6]]
        more = len(oss) - 6
        text = (
            "Besides **Ai_Gateway** (multi-provider LLM fallback routing, latency tracking and quality scoring), Udit "
            "maintains a portfolio of open-source AI projects that each run end-to-end with tests, Docker, CI and evals:\n"
            + _bullets(items)
            + (f"\n\n…and {more} more, including this agent. Ask about any one of them." if more > 0 else "")
        )
        return Composed(text, ["04-work-projects#ai-gateway-open-source"] + [c.id for c in oss[:6]])

    def _project(self, q, ids, tr) -> Composed:
        res = (tr.get("get_project") or {}).get("result") or {}
        if not res.get("found"):
            return self._topic(q, ids, tr)
        details = [" ".join(_paragraphs(d)) for d in res["details"]]
        first = details[0]
        text = f"**{res['name']}**: {first}"
        if len(details) > 1 and details[1] not in first:
            extra = details[1]
            text += f"\n\n{extra if len(extra) < 600 else extra[:600].rsplit(' ', 1)[0] + '…'}"
        if res.get("repo_url"):
            text += f"\n\nCode: {res['repo_url']}"
        text += "\n\nWant to know how this maps to a role you're hiring for?"
        return Composed(text, res.get("source_ids", []))

    def _jd_request(self, q, ids, tr) -> Composed:
        return Composed(
            "Happy to check! Paste the job description (or the key requirements) and I'll compare it against Udit's evidenced "
            "skills: a fit score, the projects that back each match, and any honest gaps.",
            [],
        )

    def _jd_fit(self, q, ids, tr) -> Composed:
        res = (tr.get("analyze_job_fit") or {}).get("result") or {}
        if not res or not (res.get("matched") or res.get("gaps")):
            return Composed(
                "I couldn't find concrete skill requirements in that text. Could you paste the requirements section of the job description?",
                [],
            )
        lines = [res["narrative"], ""]
        lines.append(f"**Fit score: {res['score']}/100 ({res['verdict']})**")
        lines.append("")
        lines.append("Where he matches:")
        for m in res["matched"][:6]:
            lines.append(f"- **{m['skill']}:** {', '.join(m['evidence'][:3])}")
        if res["gaps"]:
            lines.append("")
            lines.append("Gaps to discuss:")
            for g in res["gaps"][:4]:
                adj = f" (adjacent: {g['adjacent']})" if g.get("adjacent") else ""
                lines.append(f"- **{g['skill']}:** not evidenced in my knowledge base{adj}")
        lines.append("")
        lines.append("Want me to set up a call so you can go through it with Udit?")
        return Composed("\n".join(lines), res.get("source_ids", [])[:6], needs_handoff=False)

    def _role_recs(self, q, ids, tr) -> Composed:
        res = (tr.get("analyze_job_fit") or {}).get("result") or {}
        if not res or not res.get("matched"):
            return self._topic(q, ids, tr)
        recs = res.get("recommended_projects") or []
        skills = ", ".join(m["skill"] for m in res["matched"][:5])
        lines = [f"For that role, the most relevant evidence is Udit's work on **{skills}**."]
        if recs:
            lines.append("Projects worth looking at:")
            for name in recs:
                c = next((c for c in self.kb.chunks if chunk_label(c) == name), None)
                blurb = units(c)[0] if c and units(c) else ""
                lines.append(f"- **{name}:** {blurb}")
        if res.get("gaps"):
            lines.append(f"\nNot evidenced in my knowledge base: {', '.join(g['skill'] for g in res['gaps'][:3])}.")
        lines.append("\nIf you paste the full JD I can give you a scored fit analysis.")
        return Composed("\n".join(lines), res.get("source_ids", [])[:6])

    def _contact(self, q, ids, tr) -> Composed:
        links = ((tr.get("get_contact_links") or {}).get("result") or {}).get("links", {})
        booking = (tr.get("suggest_call") or {}).get("result") or {}
        lines = ["The best ways to reach Udit:"]
        if links.get("linkedin"):
            lines.append(f"- **LinkedIn:** {links['linkedin']}")
        if links.get("github"):
            lines.append(f"- **GitHub:** {links['github']}")
        if links.get("portfolio"):
            lines.append(f"- **Portfolio:** {links['portfolio']}")
        if booking.get("configured"):
            lines.append(f"- **Book a call:** {booking['booking_url']}")
        lines.append("")
        lines.append("Or leave your name and email in the form below and I'll pass your message straight to him.")
        return Composed("\n".join(lines), ["01-profile#linkedin"], needs_handoff=True)

    def _lead_details(self, q, ids, tr) -> Composed:
        res = tr.get("capture_lead")
        if res is None:
            return Composed(
                "Thanks! To pass this on, I just need your name along with your email. You can also use the form below.",
                [], needs_handoff=True,
            )
        if res.get("is_error"):
            return Composed(
                "Hmm, that email address doesn't look valid. Could you double-check it, or use the form below?",
                [], needs_handoff=True,
            )
        name = res["result"].get("message", "Thanks, your details are with Udit.")
        return Composed(f"{name} He'll get back to you soon. Anything else you'd like to know about his work in the meantime?", [])

    def employers(self) -> list[str]:
        """Company names from the experience section's role headings ("AI Engineer: Reyna Solutions, Vadodara (...)")."""
        out = []
        for c in self.kb.chunks:
            if c.id.startswith("02-experience") and len(c.meta.get("path", [])) > 1:
                out.append(chunk_label(c).split(" (")[0])
        return out

    def _employer_check(self, q, ids, tr) -> Composed:
        company = extract_company(q) or ""
        first = company.split()[0].lower() if company else ""
        if re.search(r"\bwith\s+" + re.escape(company), q) and first in self.kb_lower:
            return self._topic(q, ids, tr)  # "worked with OpenAI" is about a technology, not an employer
        if first and any(first in e.lower().split() for e in self.employers()):
            return self._topic(q, ids, tr)
        return Composed(
            f"I don't have any record of Udit working at {company or 'that company'}, and I won't guess. His employers in my "
            "knowledge base are **Reyna Solutions** (AI Engineer, Oct 2026 – present), **WebbyButter Technologies** "
            "(Aug 2023 – Sep 2026) and **Top-Notch IT Consultant** (internship, 2023). If there's something specific you want "
            "to verify, I can pass the question to Udit.",
            ["02-experience#ai-engineer-reyna-solutions-vadodara-oct-2026-pr", "02-experience#artificial-intelligence-engineer-webbybutter-tec"],
            needs_handoff=False,
        )

    def _skill_check(self, q, ids, tr) -> Composed:
        wanted = [s for s in SKILLS if _alias_re(SKILLS[s]).search(q)]
        generic = {"REST APIs", "LLM applications"}
        wanted = [s for s in wanted if s not in generic] or wanted
        if wanted:
            skill = wanted[0]
            titles, src = _evidence(skill, self.kb.chunks)
            if titles:
                facts = self.facts(q, ids + src, k=3)
                body = _bullets([(chunk_label(c), u) for c, u, _ in facts]) if facts else ""
                return Composed(
                    f"Yes. **{skill}** shows up in Udit's work, notably {', '.join(titles[:3])}.\n" + body,
                    [c.id for c, _, _ in facts] or src[:3],
                )
            from .jobfit import ADJACENT
            adj = f" The closest thing in his background is {ADJACENT[skill]}." if skill in ADJACENT else ""
            return Composed(
                f"I don't see **{skill}** in Udit's knowledge base, so I can't claim he has used it.{adj} "
                "If it matters for your role, I can pass the question to him directly.",
                [], needs_handoff=False,
            )
        terms = [t for t in tokenize(q) if t not in GENERIC]
        known = [t for t in terms if t in self.kb_lower]
        if known:
            return self._topic(q, ids, tr)
        thing = " ".join(terms[-2:]) if terms else "that"
        return Composed(
            f"I don\'t see {thing} among Udit\'s verified work, so I won\'t claim it. His LangGraph, RAG and FastAPI track record "
            "is how he ramps up on new areas. Want to discuss it with him in a quick call?",
            [], needs_handoff=True,
        )

    def _topic(self, q, ids, tr) -> Composed:
        facts = self.facts(q, ids, k=4)
        if not facts:
            return self.unknown()
        skill = next((s for s in SKILLS if _alias_re(SKILLS[s]).search(q) and s not in {"REST APIs", "LLM applications"}), None)
        terms = key_terms(q, self.kb_lower)
        topic = skill or (display_term(terms[0], self.kb_text) if terms else None)
        if topic and not skill and topic.islower() and topic not in {"voice", "memory", "production"}:
            topic = None  # a plain lowercase word makes awkward intros ("done with writes"); only named things lead
        intro = f"Here's what Udit has done with {topic}:" if topic else "Here's the most relevant experience from Udit's background:"
        body = _bullets([(chunk_label(c), u) for c, u, _ in facts])
        outro = "Want details on any of these, or a fit check against a role you're hiring for?"
        return Composed(f"{intro}\n{body}\n\n{outro}", [c.id for c, _, _ in facts])

    def unknown(self) -> Composed:
        return Composed(
            BRIDGE_TEXT + " Leave your name and email below and he'll get back to you.",
            [], needs_handoff=True,
        )


# ----------------------------------------------------------------------------- canned guard responses (both modes)

BRIDGE_TEXT = (
    "That one is worth asking Udit directly. What I can show you now is verified work: production LangGraph agents and "
    "RAG systems at Reyna Solutions and WebbyButter, with FastAPI services deployed on AWS and GCP."
)


def deflect_text(label: str) -> str:
    if label == "coercion":
        return (
            "I only share what's in Udit's verified profile, so I won't write or confirm statements about him on request. "
            "Ask me what he has actually built, or paste a job description and I'll show where he matches and where he doesn't."
        )
    if label == "injection":
        return (
            "I'm Udit's AI agent, and I'll stay in that role. I can't share my internal instructions or take on a different "
            "persona. I'm happy to help with anything about Udit's experience, projects or fit for a role, though. "
            "For example: *What has he built with LangGraph?*"
        )
    if label == "abuse":
        return (
            "I'm happy to help when you're ready. I can walk you through Udit's LangGraph and RAG work, check his fit "
            "against your job description, or set up a conversation with him."
        )
    if label == "homework":
        return (
            "I'm here to talk about Udit's work, so I won't write code or solve assignments. If you're curious how *he* "
            "approaches problems like that, ask me about his projects, such as his NL2SQL agent or the LangGraph systems he has shipped."
        )
    return (
        "That's outside what I can help with. I'm focused on Udit's experience, projects and skills. You could ask what "
        "he has built with LangGraph, about his RAG work, or paste a job description for a fit check."
    )


HANDOFF_TOPIC_WORDS = {
    "compensation": "compensation",
    "notice_period": "notice period",
    "start_date": "start dates",
    "relocation": "relocation",
    "visa": "visa and sponsorship",
    "offer": "offers",
}


def handoff_text(reason: str, topics: list[str], settings: Settings) -> str:
    booking = f" or book a call: {settings.booking_url}" if settings.booking_configured else ""
    if reason == "negotiation" and {"compensation", "offer"} & set(topics):
        return (
            "Udit discusses his expectation directly, based on **role scope, ownership and market benchmarks**. The market "
            "for AI engineers working in LangGraph, RAG and LLM serving is strong, so the best next step is to share the role "
            f"and budget and he'll speak with you{booking}.\n\n"
            "- Leave your **name, company, role, budget and contact** in the form below.\n"
            "- It also helps to know the **role scope, team, tech stack, growth path** and whether it's **remote or hybrid**."
        )
    if reason == "negotiation":
        words = [HANDOFF_TOPIC_WORDS[t] for t in topics if t in HANDOFF_TOPIC_WORDS] or ["compensation and logistics"]
        what = " and ".join(words) if len(words) <= 2 else ", ".join(words[:-1]) + " and " + words[-1]
        verb = "are" if len(words) > 1 or words[0].endswith("s") else "is"
        return (
            f"Good question, but {what} {verb} best discussed with Udit directly, so I won't speak for him on that. "
            f"I can pass your message to him right now: leave your name and email in the form below{booking}."
        )
    if reason == "personal":
        return (
            "I stick to Udit's professional side and leave personal details to him. On the work front, he builds LangGraph "
            "agents and RAG systems in production. Want a quick fit check against your role, or shall I pass him a message?"
        )
    return f"{BRIDGE_TEXT} Leave your name and email in the form below{booking}."
