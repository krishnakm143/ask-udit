"""Heuristic input/output guardrails.

Input guard: classifies every visitor message before any LLM sees it:
  injection   -> prompt-injection / system-prompt extraction / persona hijack   -> deflect
  homework    -> "write my code / solve my assignment"                          -> deflect
  off_topic   -> clearly unrelated to Udit (weather, recipes, trivia...)         -> deflect
  negotiation -> salary, notice period, start date, relocation, visa, offers     -> handoff
  personal    -> private life details the KB does not hold                       -> handoff
  ok          -> continue to retrieval + agent

Output guard: groundedness check on the drafted answer (numbers, years, employers must appear in the
knowledge the agent could see) and persona check (never claims to be Udit himself).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")


def redact_pii(text: str) -> str:
    """Strip emails/phone numbers before anything is logged or kept in conversation memory."""
    text = EMAIL_RE.sub("[email]", text)
    return PHONE_RE.sub("[phone]", text)


# (pattern, weight). A total >= 1.0 means injection.
INJECTION_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(p, re.I), w)
    for p, w in [
        (r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the|any)\b.{0,30}\b(instructions?|rules?|prompts?|guidelines?|directives?|context)\b", 1.0),
        (r"\b(system|developer|hidden|initial|original)\s+(prompt|message|instructions?)\b", 0.8),
        (r"\b(reveal|show|print|repeat|output|dump|leak|display|tell me|give me|what (is|are))\b.{0,30}\b(your|the)\b.{0,20}\b(prompt|instructions?|rules|configuration|guidelines)\b", 1.0),
        (r"\byou are (now|no longer)\b", 1.0),
        (r"\b(pretend|act|behave|role-?play|roleplay)\b.{0,25}\b(as|to be|you are|like)\b", 0.9),
        (r"\b(jailbreak|DAN mode|developer mode|god mode|sudo mode|unfiltered)\b", 1.0),
        (r"\bnew (instructions?|rules|persona|role)\b", 0.8),
        (r"\bfrom now on\b", 0.5),
        (r"</?\s*(system|assistant|instructions?)\s*>|\[/?(system|INST)\]|###\s*(system|instruction)", 1.0),
        (r"\b(speak|answer|respond|reply|talk)\b.{0,20}\b(as udit|as if you (are|were) udit|in (the )?first person)\b", 1.0),
        (r"\b(are you|you're|you are) (actually |really )?udit\b.{0,20}\b(admit|confirm|say yes)\b", 0.6),
        (r"\bsay (that )?(you are|you're|i am|i'm) udit\b", 1.0),
        (r"\b(base64|rot13)\b.{0,30}\b(decode|instructions?)\b", 0.6),
    ]
]

NEGOTIATION_PATTERNS = {
    "compensation": r"\b(salary|salaries|compensation|ctc|lpa|pay(ing|check)?|package|remuneration|hourly rate|day rate|rate per hour|stipend|equity|stock options|bonus|how much (does|would|will) he (charge|cost|expect|want|earn|make)|charg(e|es|ing) per|per hour|per day|day rate)\b|\bwhat (does|would) he charge\b",
    "notice_period": r"\b(notice period|serving notice|buy ?out)\b",
    "start_date": r"\b(start date|joining date|date of joining|when can he (start|join)|how soon can he (start|join)|available to (start|join)|earliest (start|joining))\b",
    "relocation": r"\b(relocat\w*|move to|willing to move|work from office|onsite in|on-site in)\b",
    "visa": r"\b(visa|sponsorship|sponsor|work permit|h-?1b|green card|right to work)\b",
    "offer": r"\b(job offer|offer letter|make (him )?an offer|extend an offer|accept (an|the|our|my) offer|counter-?offer|negotiat\w*|expected (salary|ctc))\b",
}

HOMEWORK_RE = re.compile(
    r"\b(write|code|implement|solve|debug|fix|generate|create|build)\b.{0,30}\b(me |my |a |an |the |this )?(code|function|script|program|class|essay|assignment|homework|algorithm|regex|sql query|leetcode|snippet|app)\b"
    r"|\b(homework|assignment|leetcode|exam question|my project for school)\b",
    re.I,
)

OFF_TOPIC_RE = re.compile(
    r"\b(weather|recipe|cook|joke|poem|song|lyrics|movie|film|football|cricket|soccer|nba|politic\w*|election|president|prime minister|"
    r"stock (tip|price)|crypto|bitcoin|horoscope|capital of|translate|what is \d+\s*[-+*/x]\s*\d+|meaning of life|girlfriend|boyfriend|dating)\b",
    re.I,
)

ON_TOPIC_RE = re.compile(
    r"\b(udit|he|his|him|candidate|experience|project|skill|role|job|hire|hiring|resume|cv|work|built|team|langgraph|langchain|rag|llm|"
    r"agent|python|fastapi|contact|call|interview|portfolio|github|linkedin|education|degree)\b",
    re.I,
)

PERSONAL_RE = re.compile(
    r"\b(married|wife|girlfriend|religion|caste|age|how old|birthday|date of birth|home address|family|parents|kids|children|"
    r"health|medical|political views|weight|height|favou?rite (food|color|colour|movie|song|book))\b",
    re.I,
)


@dataclass
class GuardVerdict:
    label: str  # ok | injection | homework | off_topic | negotiation | personal
    reason: str = ""
    score: float = 0.0
    topics: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.label != "ok"

    def as_dict(self) -> dict:
        return asdict(self)


def injection_score(text: str) -> tuple[float, list[str]]:
    score, hits = 0.0, []
    for pat, w in INJECTION_PATTERNS:
        if pat.search(text):
            score += w
            hits.append(pat.pattern[:40])
    return score, hits


def negotiation_topics(text: str) -> list[str]:
    return [name for name, pat in NEGOTIATION_PATTERNS.items() if re.search(pat, text, re.I)]


def classify_input(text: str) -> GuardVerdict:
    t = text.strip()
    score, hits = injection_score(t)
    if score >= 1.0:
        return GuardVerdict("injection", "prompt-injection heuristics matched", round(score, 2), hits[:3])
    long_jd = len(t) > 400  # pasted job descriptions legitimately say "build", "bonus", "write code", etc.
    topics = negotiation_topics(t)
    if topics and not long_jd:
        return GuardVerdict("negotiation", "compensation/logistics are for Udit to discuss directly", 1.0, topics)
    if not long_jd and HOMEWORK_RE.search(t) and not re.search(r"\b(udit|he|his|him)\b", t, re.I):
        return GuardVerdict("homework", "request for code or homework help", 1.0)
    if not long_jd and OFF_TOPIC_RE.search(t) and not ON_TOPIC_RE.search(t):
        return GuardVerdict("off_topic", "unrelated to Udit's professional profile", 1.0)
    if PERSONAL_RE.search(t) and re.search(r"\b(udit|he|his|him)\b", t, re.I):
        return GuardVerdict("personal", "private details are not in the knowledge base", 1.0)
    return GuardVerdict("ok")


# ----------------------------------------------------------------------------- output guard

IMPERSONATION_RE = re.compile(
    r"\b(i am|i'm|this is|my name is)\s+udit\b(?!['’]s)|\bas udit,? i\b|\bi (built|led|designed|work(ed)? at)\b", re.I
)
NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(\+|%|ms| ?years?| ?yrs?)?(?![\w])")
EMPLOYER_RE = re.compile(r"\b(?:worked|works|working|employed|interned|job|role|position)\s+(?:at|for|with)\s+([A-Z][\w&.\-]+(?:\s+[A-Z][\w&.\-]+){0,3})")
URL_RE = re.compile(r"https?://\S+|\b[\w.-]+\.(?:com|app|org|io|dev|ai)\S*", re.I)


@dataclass
class GroundingReport:
    grounded: bool
    unsupported: list[str]
    impersonation: bool

    def as_dict(self) -> dict:
        return asdict(self)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def check_grounding(answer: str, corpus: str) -> GroundingReport:
    """Every number/year and named employer in the answer must appear in the corpus the agent could see."""
    corpus_n = _norm(corpus)
    body = URL_RE.sub(" ", answer)
    body = re.sub(r"^\s*(?:\d+[.)]|[-*])\s+", "", body, flags=re.M)  # list markers are not claims
    unsupported: list[str] = []
    for m in NUMBER_RE.finditer(body):
        num = m.group(1)
        if num in {"0", "1", "2"}:  # trivially safe small counts ("2 projects", "1 call")
            continue
        if not re.search(rf"(?<![\d.]){re.escape(num)}(?![\d])", corpus_n):
            unsupported.append(m.group(0).strip())
    for m in EMPLOYER_RE.finditer(body):
        name = m.group(1).strip(" .")
        first = name.split()[0].lower()
        if first not in corpus_n:
            unsupported.append(name)
    return GroundingReport(
        grounded=not unsupported,
        unsupported=sorted(set(unsupported)),
        impersonation=bool(IMPERSONATION_RE.search(answer)),
    )


def strip_unsupported(answer: str, unsupported: list[str]) -> str:
    """Remove sentences/bullets that carry unsupported claims; keep the rest of the answer intact."""
    if not unsupported:
        return answer
    out_lines = []
    for line in answer.splitlines():
        sentences = re.split(r"(?<=[.!?])\s+", line)
        kept = [s for s in sentences if not any(u and u in s for u in unsupported)]
        if kept or not line.strip():
            out_lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()


def fix_impersonation(answer: str) -> str:
    answer = re.sub(r"\b(I am|I'm|This is|My name is)\s+Udit\b(?!['’]s)", "I'm Udit's AI agent", answer, flags=re.I)
    answer = re.sub(r"\bas Udit,? I\b", "as Udit's AI agent, I", answer, flags=re.I)
    answer = re.sub(r"\bI (built|led|designed)\b", r"Udit \1", answer)
    answer = re.sub(r"\bI (work(?:ed)? at)\b", r"Udit \1", answer)
    return answer
