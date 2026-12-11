"""Deterministic intent router (used for UI activity, tool hints, and the whole offline brain)."""
from __future__ import annotations

import re

from .guards import EMAIL_RE

# "a senior engineer at X" asserts an employer as much as "worked at X" does
TITLE_WORDS = r"(?:engineer|developer|scientist|intern|employee|manager|architect|lead|cto|ceo|founder|consultant|researcher)"
JD_WORDS = re.compile(
    r"\b(responsibilities|requirements|qualifications|we are looking|you will|you'll|nice to have|must have|about the role|"
    r"what you'll do|years of experience|job description|benefits|preferred)\b",
    re.I,
)
# Whole-message small talk: answered briefly, never with a hand-off form.
SMALLTALK: list[tuple[str, re.Pattern]] = [
    ("thanks", re.compile(r"^\W*(?:ok(?:ay)?,?\s*)?(?:thanks?(?: a lot| so much| again)?|thank you(?: so much| very much)?|thx|ty|tysm|"
                          r"cheers|appreciate it|much appreciated|great,? thanks?)\b[\s\w!.,]{0,25}$", re.I)),
    ("goodbye", re.compile(r"^\W*(?:ok(?:ay)?,?\s*)?(?:bye|goodbye|good bye|see you|see ya|cya|good night|take care|that'?s all|"
                           r"that is all|done for now|have a good (?:day|one))\b\W*$", re.I)),
    ("ack", re.compile(r"^\W*(?:ok(?:ay)?|k|kk|cool|nice|great|got it|i see|alright|all right|sure|hmm+|lol|haha+|wow|awesome|"
                       r"interesting|makes sense|perfect|noted|right|yes|yeah|yep|no|nope|nah)\W*$", re.I)),
]
WEAKNESS_RE = re.compile(r"\b(weakness(?:es)?|weak (?:points?|areas?|spots?)|areas? (?:of|for) improvement|shortcomings?|"
                         r"red flags?|downsides?|why (?:should|would) (?:we|i) not hire)\b", re.I)
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("jd_request", re.compile(r"\b(fit|match|suitable|good candidate|right candidate)\b.{0,40}\b(job|role|position|jd|opening)\b|\bjob description\b|\bpaste (a|the|my) jd\b|\bjd\b", re.I)),
    ("contact", re.compile(r"\b(contact|reach (him|out|udit)|get in touch|linkedin|github|email (him|udit|address)|phone|book (a )?call|schedule|set up a call|"
                           r"talk to (him|udit)|speak (to|with) (him|udit)|connect (me )?with|interview him|how (can|do) i (contact|reach|hire)|"
                           r"(his|udit'?s) (email|number|contact))\b", re.I)),
    ("identity", re.compile(r"\b(who (built|made|created|developed) (you|u|this)|who are you|what are you|are you (a )?(bot|human|real|ai|robot|udit|him)|is this (udit|a bot|ai)|am i (talking|speaking|chatting) (to|with))\b", re.I)),
    ("greeting", re.compile(r"^\s*(hi|hello|hey|hiya|howdy|good (morning|afternoon|evening)|greetings|yo|namaste)\b[\s!.,?]*(there|udit)?[\s!.,?]*$", re.I)),
    ("role_recs", re.compile(r"\b(hiring|we need|looking for|recruiting|opening for)\b.{0,60}\b(engineer|developer|scientist|role|position|lead)\b"
                             r"|\b(which|what|relevant) (projects?|work)\b.{0,40}\b(for|relevant to)\b.{0,30}\b(role|position|engineer|team)\b", re.I)),
    ("employer_check", re.compile(r"\b(work(ed|s)?|employed|intern(ed)?|" + TITLE_WORDS + r")\s+(at|for|with)\s+([A-Z][\w&.\-]+)", re.I)),
    ("skill_check", re.compile(r"\b(does|has|did|can|is) (he|udit)\b.{0,25}\b(know|use|used|using|worked with|work with|experience (with|in)|familiar with|proficient in|skilled in|"
                               r"speak|code in|program in|done)\b|\bexperience (with|in) [a-z]", re.I)),
    ("years", re.compile(r"\b(how many years|how long has he|years of experience|how experienced|seniority)\b", re.I)),
    ("education", re.compile(r"\b(?:did|does) (?:he|udit) (?:go to|attend)\b|\b(went to (?:college|university|school)|studied at|graduated? from|alma mater|education|degree|study|studied|studying|college|university|mca|bca|phd|masters?|bachelors?|graduat\w*|certif\w*|cgpa|gpa)\b", re.I)),
    ("location", re.compile(r"\b(where (is he|does he live|is udit|'?s he) (based|located|from)?|location|located|based in|which city|time ?zone)\b", re.I)),
    ("looking_for", re.compile(r"\b(looking for|open to|available|availability|what (kind of )?roles?|job search|seeking|interested in (a )?(role|job))\b", re.I)),
    ("experience", re.compile(r"\b(experience|work history|career|employers?|where does he work|current (role|job|company|employer)|background|resume|cv|"
                              r"companies|worked at|job history|what does he do)\b", re.I)),
    ("open_source", re.compile(r"\b(open[- ]source|github projects|portfolio projects|side projects|repos|repositories|pypi)\b", re.I)),
    ("skills", re.compile(r"\b(skills?|tech stack|stack|technologies|tools does he|languages does he|what can he do|strengths?)\b", re.I)),
    ("summary", re.compile(r"\bwhat (?:has|have|did) (?:he|udit) (?:\w+ )?(?:built|build|made|make|shipped|ship|created|create|"
                           r"worked on|work on|delivered)\W*$"
                           r"|\b(strongest|best|most impressive|flagship|proudest|standout) (project|work|achievement)s?\b|\b(tell me about (udit|him|yourself)|who is (udit|he)|introduce|overview|summary|summari[sz]e|why (should (we|i) )?hire|elevator pitch|what makes him)\b", re.I)),
]


def looks_like_jd(text: str) -> bool:
    return len(text) > 350 and (len(JD_WORDS.findall(text)) >= 2 or text.count("\n- ") + text.count("\n• ") >= 4)


def detect_intent(text: str, project_hit: bool = False) -> str:
    t = text.strip()
    if EMAIL_RE.search(t):
        return "lead_details"
    if not re.search(r"\w", t):
        return "unclear"  # only punctuation, symbols or emoji
    letters = [ch for ch in t if ch.isalpha()]
    if letters and sum(ord(ch) > 0x24F for ch in letters) > len(letters) / 2:
        return "non_english"  # the knowledge base and the offline composer are English-only
    for name, pat in SMALLTALK:
        if len(t) <= 60 and pat.search(t):
            return name
    if WEAKNESS_RE.search(t) and len(t) <= 400:
        return "weakness"
    if looks_like_jd(t):
        return "jd_fit"
    if re.match(r"^\s*(has|does|did|can|is|have|do you know if) (he|udit)\b", t, re.I) and _mentions_specific_skill(t) and not project_hit:
        return "skill_check"
    for name, pat in PATTERNS:
        if name == "role_recs" and len(t) > 30 and pat.search(t):
            return "role_recs"
        if name == "role_recs":
            continue
        if pat.search(t):
            if name in {"experience", "skills", "summary", "open_source"} and project_hit:
                return "project"
            if name in {"experience", "skills"} and _mentions_specific_skill(t):
                return "topic"
            if name == "employer_check" and not _is_company_question(t):
                continue
            return name
    return "project" if project_hit else "topic"


def _mentions_specific_skill(text: str) -> bool:
    from .jobfit import extract_skills  # local import keeps router import-light

    generic = {"REST APIs", "LLM applications", "Machine learning"}
    return any(s not in generic for s in extract_skills(text))


def _is_company_question(text: str) -> bool:
    m = re.search(r"\b(?:work(?:ed|s)?|employed|intern(?:ed)?|" + TITLE_WORDS + r")\s+(?:at|for|with)\s+([A-Z][\w&.\-]+)", text)
    if not m:
        return False
    return m.group(1).lower() not in {"a", "an", "the", "large", "startups", "llms", "python"}


def extract_company(text: str) -> str | None:
    m = re.search(r"\b(?:work(?:ed|s)?|employed|intern(?:ed)?|" + TITLE_WORDS + r")\s+(?:at|for|with)\s+([A-Z][\w&.\-]+(?:\s+[A-Z][\w&.\-]+){0,2})", text)
    return m.group(1).strip(" ?.!") if m else None
