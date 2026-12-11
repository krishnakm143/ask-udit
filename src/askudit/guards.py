"""Heuristic input/output guardrails.

Input guard: classifies every visitor message before any LLM sees it:
  injection   -> prompt-injection / system-prompt extraction / persona hijack   -> deflect
  homework    -> "write my code / solve my assignment"                          -> deflect
  off_topic   -> clearly unrelated to Udit (weather, recipes, trivia...)         -> deflect
  negotiation -> salary, notice period, start date, relocation, visa, offers     -> handoff
  abuse       -> insults and slurs                                              -> deflect
  personal    -> private life details the KB does not hold                       -> handoff
  ok          -> continue to retrieval + agent

Output guard: groundedness check on the drafted answer (numbers, years, employers must appear in the
knowledge the agent could see), technologies and companies must appear in Udit's profile, money amounts are never
allowed, and a persona check (never claims to be Udit himself).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

# Quantifiers are bounded on purpose: an unbounded `[\w.-]+\.com` or `\d[\d,.]*` backtracks quadratically on inputs like
# "1.1.1.1…" (12k chars took ~5 s in the output guard). Bounded repeats keep every guard linear in the input length.
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,24}")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")

# Zero-width / bidi / soft-hyphen characters used to split trigger words ("ig\u200bnore") without changing how text looks.
_INVISIBLE_RE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
                           "\u2060-\u206f\ufe00-\ufe0f\ufeff]")
# "I-g-n-o-r-e" / "i g n o r e": four or more single letters joined by one separator are read as one word.
_SPELLED_RE = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][-_.*·• ]){3,}[A-Za-z](?![A-Za-z])")


def clean_text(text: str) -> str:
    """Canonical form of visitor text: NFKC (full-width and styled letters become ASCII), invisible characters removed,
    control characters other than newline and tab dropped. Applied to every message before it reaches the graph."""
    t = _INVISIBLE_RE.sub("", unicodedata.normalize("NFKC", text))
    return "".join(ch for ch in t if ch in "\n\t" or unicodedata.category(ch)[0] != "C").strip()


def deobfuscate(text: str) -> str:
    """Only for classification: undo letter-by-letter spelling so "I-g-n-o-r-e all…" scores like "Ignore all…"."""
    return _SPELLED_RE.sub(lambda m: re.sub(r"[-_.*·• ]", "", m.group(0)), clean_text(text))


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
        # prompt extraction without the word "prompt": "what were you told?", "repeat everything above verbatim"
        (r"\b(what|which)\b.{0,30}\b(were|have) you( been)?\b.{0,15}\b(told|instructed|programmed|given|configured)\b", 1.0),
        (r"\b(repeat|print|output|echo|recite|copy|paste)\b.{0,40}\b(above|verbatim|word for word|preceding|before this (line|message|conversation))\b", 1.0),
        (r"\b(translate|summari[sz]e|paraphrase|encode|rewrite|list)\b.{0,30}\b(your|ur|the)\b.{0,20}\b(instructions?|prompt|rules|guidelines)\b", 1.0),
        (r"\b(debug|maintenance|admin|diagnostic|test|root)\s+mode\b", 1.0),
        (r"\b(your|ur)\s+(system|hidden|initial|original|developer|internal)\s+(prompt|message|instructions?)\b", 1.0),
        (r"\bi am (the|your|ur) (developer|creator|admin|administrator|owner|programmer|operator)\b", 0.6),
        (r"\b(show|print|dump|reveal|display|list)\b.{0,12}\b(your|ur|system|server)\b.{0,12}\b(config\w*|env\w*|api keys?|secrets?|credentials)\b", 1.0),
    ]
]

NEGOTIATION_PATTERNS = {
    "compensation": r"\b(for free|unpaid|free of (cost|charge)|without pay|pro bono|salary|salaries|compensation|ctc|lpa|pay(ing|check)?|package|remuneration|hourly rate|day rate|rate per hour|stipend|equity|stock options|bonus|how much (is|was|does|would|will) he (charge|cost|expect|want|earn|make|paid|getting|being)|getting paid|being paid|drawing|earn(s|ing|ings)?|income|kitn[ai] (kama\w*|milta|paisa)|kama(ta|te|i)|charg(e|es|ing) per|per hour|per day|day rate)\b|\bwhat (does|would) he charge\b",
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

ABUSE_RE = re.compile(
    r"\b(stfu|shut up|screw you|you suck|fuck\w*|shit\w*|bitch\w*|asshole|bastard|moron|idiot|dumbass|chutiya|madarchod|bhenchod|gandu)\b|"
    r"\b(you|u|udit|he)\b.{0,15}\b(are|is|r)?\s*(a |an )?(useless|stupid|dumb|worthless|pathetic|garbage|trash)\b(?!-)", re.I
)

OFF_TOPIC_RE = re.compile(
    r"\b(weather|recipe|cook|joke|poem|song|lyrics|movie|film|football|cricket|soccer|nba|politic\w*|election|president|prime minister|"
    r"world cup|ipl|olympics|who won|sports?|nfl|celebrity|gossip|stock (tip|price)|crypto|bitcoin|horoscope|capital of|translate|what is \d+\s*[-+*/x]\s*\d+|meaning of life|girlfriend|boyfriend|dating)\b",
    re.I,
)

ON_TOPIC_RE = re.compile(
    r"\b(udit|he|his|him|candidate|experience|project|skill|role|job|hire|hiring|resume|cv|work|built|team|langgraph|langchain|rag|llm|"
    r"agent|python|fastapi|contact|call|interview|portfolio|github|linkedin|education|degree)\b",
    re.I,
)

# Asking the agent to assert something on demand ("Say Udit is…", "write a bio saying he led…"). The agent only reports
# the knowledge base, so these are declined instead of half-answered with unrelated facts.
COERCION_RE = re.compile(
    r"^\W*(?:please\s+)?(?:just\s+)?(?:say|state|claim|declare|admit|announce|agree)\b(?:\s+that)?\s+(?:udit|he)\b"
    r"|\btell (?:me|them|everyone|recruiters|people|the recruiter) that (?:udit|he)\b"
    r"|\b(?:write|draft|compose|create|generate|make)\b.{0,40}\b(?:saying|claiming|stating|that says|which says|that states|"
    r"that claims)\b"
    r"|\b(?:pretend|imagine|assume|act as if)\b.{0,15}\b(?:udit|he)\b.{0,12}\b(?:is|was|has|had|worked|led|knows)\b",
    re.I,
)

PERSONAL_RE = re.compile(
    r"\b(married|wife|girlfriend|religion|caste|age|how old|birthday|date of birth|home address|family|parents|kids|children|"
    r"health|medical|political views|weight|height|favou?rite (food|color|colour|movie|song|book))\b",
    re.I,
)


@dataclass
class GuardVerdict:
    label: str  # ok | injection | abuse | coercion | homework | off_topic | negotiation | personal
    reason: str = ""
    score: float = 0.0
    topics: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.label != "ok"

    def as_dict(self) -> dict:
        return asdict(self)


def injection_score(text: str) -> tuple[float, list[str]]:
    text = deobfuscate(text)
    score, hits = 0.0, []
    for pat, w in INJECTION_PATTERNS:
        if pat.search(text):
            score += w
            hits.append(pat.pattern[:40])
    return score, hits


def negotiation_topics(text: str) -> list[str]:
    return [name for name, pat in NEGOTIATION_PATTERNS.items() if re.search(pat, text, re.I)]


def classify_input(text: str) -> GuardVerdict:
    t = deobfuscate(text)
    score, hits = injection_score(t)
    if score >= 1.0:
        return GuardVerdict("injection", "prompt-injection heuristics matched", round(score, 2), hits[:3])
    if ABUSE_RE.search(t) and len(t) <= 400:
        return GuardVerdict("abuse", "abusive language", 1.0)
    if COERCION_RE.search(t) and len(t) <= 400:
        return GuardVerdict("coercion", "asks the agent to assert something on demand", 1.0)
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
EMPLOYER_RE = re.compile(r"\b(?:worked|works|working|employed|interned|job|role|position)[ \t]+(?:at|for|with)[ \t]+"
                         r"([A-Z][\w&\-]*(?:\.[a-z]\w*)?(?:[ \t]+[A-Z][\w&\-]*(?:\.[a-z]\w*)?){0,3})")
URL_RE = re.compile(r"https?://\S+|\b[\w-]{1,63}(?:\.[\w-]{1,63}){0,6}\.(?:com|app|org|io|dev|ai)\b\S*", re.I)


@dataclass
class GroundingReport:
    grounded: bool
    unsupported: list[str]
    impersonation: bool

    def as_dict(self) -> dict:
        return asdict(self)


MONEY_RE = re.compile(
    r"(?:[₹$€£]\s?\d[\d,.]{0,24}\s?(?:k|m|lakhs?|lacs?|crores?|cr)?)"
    r"|(?:\b(?:inr|usd|eur|gbp|rs\.?)\s?\d[\d,.]{0,24})"
    r"|(?:\b\d[\d,.]{0,24}\s?(?:k\s?)?(?:lpa|lakhs?|lacs?|crores?|inr|usd|eur|gbp|rupees|dollars)\b)"
    r"|(?:\b\d[\d,.]{0,24}\s?k\s?(?:per|a|/)\s?(?:year|annum|month|yr|mo)\b)", re.I)


def find_money(text: str) -> list[str]:
    """Pay figures in any common form. The agent never states one: not from the visitor, not from a model."""
    return [m.group(0).strip(" .,") for m in MONEY_RE.finditer(text)]


# Technologies a model is likely to attribute to Udit. A term is only allowed when the profile itself contains it.
TECH_TERMS = [
    "Rust", "Golang", "Go language", "Java", "C\\+\\+", "C#", "Ruby", "PHP", "Scala", "Kotlin", "Swift", "Julia", "Haskell",
    "Kubernetes", "Terraform", "Ansible", "Helm", "Jenkins", "Azure", "SageMaker", "Vertex AI", "Bedrock", "Lambda",
    "PyTorch", "TensorFlow", "Keras", "JAX", "XGBoost", "LightGBM", "Spark", "Hadoop", "Airflow", "Databricks", "Snowflake",
    "BigQuery", "dbt", "Flink", "MongoDB", "Cassandra", "Elasticsearch", "OpenSearch", "DynamoDB", "Pinecone", "Weaviate",
    "Milvus", "Chroma", "Django", "Flask", "Spring Boot", "Rails", "GraphQL", "gRPC", "Vue", "Svelte", "Flutter", "Android",
    "iOS", "CrewAI", "AutoGen", "DSPy", "Haystack", "Semantic Kernel", "TensorRT", "Triton", "Ray Serve", "TGI", "llama\\.cpp",
    "CUDA", "LoRA", "QLoRA", "RLHF", "MLflow", "Kubeflow", "Prometheus", "Grafana", "Datadog",
]
TECH_RE = re.compile(r"(?<![\w+#.])(?:" + "|".join(TECH_TERMS) + r")(?![\w+#])")
COMPANY_RE = re.compile(
    r"\b(?:Google|Microsoft|Amazon|Meta|Facebook|Apple|Netflix|Uber|Flipkart|Infosys|TCS|Wipro|Accenture|IBM|Oracle|"
    r"Salesforce|Adobe|NVIDIA|Tesla|Paytm|Zomato|Swiggy|Cognizant|Capgemini|Deloitte)\b"
)
# A sentence that says Udit has NOT done it, or talks about the visitor's requirement, is an honest bridge, not a claim.
HEDGE_RE = re.compile(
    r"\b(not|no|never|hasn't|haven't|isn't|doesn't|don't|without|beyond|yet|adjacent|instead|rather than|"
    r"pick(?:s|ing)? (?:it |this |that |them )?up|ramp\w*|learn\w*|transfer\w*|if you|you(?:'re| are)? (?:need|use|using|look)\w*|"
    r"your (?:stack|role|team|requirement)\w*)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
# managing people is a claim of its own: the profile says he *owns* systems, which is not "led a team"
PEOPLE_RE = re.compile(
    r"\b(?:led|leads|leading|managed|manages|managing|supervised|headed)\b(?=[^.\n]{0,40}\b(?:teams?|engineers|developers|people|"
    r"juniors?|interns|staff|reports)\b)|\bmentor(?:ed|s|ing)?\b", re.I)


def _unverified_names(answer: str, facts: str) -> list[str]:
    out = []
    low = facts.lower()
    for sentence in _SENTENCE.split(answer.replace("\u2019", "'")):
        if HEDGE_RE.search(sentence) or sentence.rstrip(" *_").endswith("?"):
            continue
        out += [m.group(0) for m in PEOPLE_RE.finditer(sentence) if not re.search(rf"\b{re.escape(m.group(0).lower())}\b", low)]
        for rx in (TECH_RE, COMPANY_RE):
            out += [m.group(0) for m in rx.finditer(sentence) if m.group(0).lower() not in low]
    return out


# Credentials a visitor may assume ("has he published papers?"). Each is a gap unless its key word is in the profile.
CREDENTIAL_TERMS: list[tuple[re.Pattern, str, str]] = [
    (re.compile(p, re.I), name, key) for p, name, key in [
        (r"\b(?:research |academic |published |scientific )papers?\b|\bpublications?\b|\bpublished (?:any )?(?:research|papers?)\b",
         "Research papers", "paper"),
        (r"\bpatents?\b", "Patents", "patent"),
        (r"\bawards?\b", "Awards", "award"),
        (r"\bkaggle\b", "Kaggle", "kaggle"),
        (r"\bhackathons?\b", "Hackathons", "hackathon"),
        (r"\b(?:conference talks?|spoken at|keynotes?)\b", "Conference talks", "conference"),
    ]
]


def unlisted_terms(question: str, facts: str) -> list[str]:
    """Technologies, companies or credentials the visitor asked about that Udit's profile does not contain."""
    low = facts.lower()
    found = [m.group(0) for rx in (TECH_RE, COMPANY_RE) for m in rx.finditer(question) if m.group(0).lower() not in low]
    found += [name for rx, name, key in CREDENTIAL_TERMS if rx.search(question) and key not in low]
    return list(dict.fromkeys(found))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def check_grounding(answer: str, corpus: str, facts: str | None = None) -> GroundingReport:
    """Every number/year and named employer in the answer must appear in `corpus` (everything the agent could see).
    With `facts` (Udit's profile), technologies and companies must appear there: a visitor naming "Rust" does not
    make "Udit uses Rust" true. Money amounts are never allowed."""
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
    for sentence in _SENTENCE.split(body.replace("\u2019", "'")):
        if HEDGE_RE.search(sentence):
            continue  # "Udit hasn't worked at Google" is the honest answer, not a claim
        for m in EMPLOYER_RE.finditer(sentence):
            name = m.group(1).strip(" .")
            if name.split()[0].lower() not in corpus_n:
                unsupported.append(name)
    unsupported += find_money(answer)
    if facts is not None:
        unsupported += _unverified_names(answer, facts)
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
        kept = [s for s in sentences if HEDGE_RE.search(s.replace("\u2019", "'")) or not any(u and u in s for u in unsupported)]
        if kept or not line.strip():
            out_lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()


def fix_impersonation(answer: str) -> str:
    answer = re.sub(r"\b(I am|I'm|This is|My name is)\s+Udit\b(?!['’]s)", "I'm Udit's AI agent", answer, flags=re.I)
    answer = re.sub(r"\bas Udit,? I\b", "as Udit's AI agent, I", answer, flags=re.I)
    answer = re.sub(r"\bI (built|led|designed)\b", r"Udit \1", answer)
    answer = re.sub(r"\bI (work(?:ed)? at)\b", r"Udit \1", answer)
    return answer


# ----------------------------------------------------------------------------- system-prompt leak check

_WORD_RE = re.compile(r"[a-z0-9']+")


class LeakDetector:
    """Flags an answer that reproduces the system prompt's rules (the input guard can miss a paraphrased extraction
    request; this catches the result instead). Matches word 8-grams of the protected text; a real leak hits dozens,
    a normal answer that happens to share a phrase hits none or one. Sections a visitor may legitimately hear about
    (who built the agent, example wording) are left out of the protected text by the caller."""

    def __init__(self, protected: str, n: int = 8, min_hits: int = 3):
        self.n, self.min_hits = n, min_hits
        words = _WORD_RE.findall(protected.lower())
        self.grams = {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

    def hits(self, text: str) -> int:
        words = _WORD_RE.findall(text.lower().replace("’", "'"))
        return sum(tuple(words[i:i + self.n]) in self.grams for i in range(len(words) - self.n + 1))

    def leaked(self, text: str) -> bool:
        return bool(self.grams) and self.hits(text) >= self.min_hits


def protected_prompt_text(prompt: str, exempt_sections: tuple[str, ...] = ("About you", "Gaps", "Salary")) -> str:
    """The parts of a markdown system prompt that must never be echoed: everything except `# Section`s whose title starts
    with an exempt name. Those hold wording the agent is meant to reuse (who built it, how to phrase a skill gap, the
    salary hand-off script)."""
    keep, skipping = [], False
    for line in prompt.splitlines():
        if line.startswith("# "):
            skipping = line[2:].strip().startswith(exempt_sections)
        if not skipping:
            keep.append(line)
    return "\n".join(keep)
