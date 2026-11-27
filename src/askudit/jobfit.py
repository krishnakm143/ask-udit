"""Deterministic job-description fit analysis against the knowledge base.

1. Extract skills from the JD with a curated alias taxonomy (weighted: required > unspecified > nice-to-have).
2. For each skill, look for evidence in the KB and collect the projects/roles that show it.
3. Score = weighted share of JD skills that are evidenced; years-of-experience gaps are reported honestly.
4. An LLM narrative (Claude when available) sits on top, with a heuristic fallback.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from pydantic import BaseModel, ConfigDict

from .knowledge import Chunk
from .llm import LLMClient

# canonical skill -> regex aliases (matched case-insensitively with word boundaries)
SKILLS: dict[str, list[str]] = {
    "Python": [r"python"],
    "LangGraph": [r"langgraph"],
    "LangChain": [r"langchain"],
    "LlamaIndex": [r"llama ?index"],
    "LLM applications": [r"llms?", r"large language models?", r"generative ai", r"gen ?ai"],
    "AI agents": [r"agents?", r"agentic", r"multi-agent", r"autonomous agents?"],
    "RAG": [r"rag", r"retrieval[- ]augmented", r"retrieval pipelines?"],
    "Vector databases": [r"vector (db|database|store|search)s?", r"qdrant", r"faiss", r"pgvector", r"pinecone", r"weaviate", r"milvus", r"chroma(db)?"],
    "Embeddings": [r"embeddings?"],
    "Prompt engineering": [r"prompt engineering", r"prompt design", r"prompting"],
    "Tool / function calling": [r"tool[- ]calling", r"function[- ]calling", r"tool use"],
    "MCP": [r"mcp", r"model context protocol"],
    "LLM evaluation": [r"evals?", r"llm evaluation", r"evaluation (framework|pipeline)s?", r"model evaluation"],
    "Observability / tracing": [r"langsmith", r"observability", r"tracing", r"opentelemetry"],
    "Guardrails / AI safety": [r"guardrails?", r"ai safety", r"responsible ai"],
    "Fine-tuning": [r"fine[- ]?tun(e|ing)", r"lora", r"peft"],
    "Machine learning": [r"machine learning", r"ml models?", r"classical ml", r"predictive model(l)?ing"],
    "scikit-learn": [r"scikit[- ]learn", r"sklearn"],
    "Feature engineering": [r"feature engineering"],
    "NumPy / Pandas": [r"numpy", r"pandas"],
    "NLP": [r"nlp", r"natural language processing"],
    "Voice AI (STT/TTS)": [r"stt", r"tts", r"speech[- ]to[- ]text", r"text[- ]to[- ]speech", r"voice", r"speech"],
    "HuggingFace": [r"hugging ?face", r"transformers library"],
    "Multi-provider LLMs": [r"openai", r"anthropic", r"claude", r"gemini", r"mistral", r"cohere", r"ollama"],
    "FastAPI": [r"fastapi"],
    "REST APIs": [r"rest(ful)? apis?", r"apis?"],
    "Async programming": [r"async(io)?", r"asynchronous"],
    "PostgreSQL": [r"postgres(ql)?"],
    "Redis": [r"redis"],
    "Neo4j / graph DB": [r"neo4j", r"graph databases?", r"knowledge graphs?"],
    "MySQL / SQL": [r"mysql", r"sql"],
    "Docker": [r"docker", r"containeri[sz]ed", r"containers?"],
    "CI/CD": [r"ci/cd", r"github actions", r"continuous integration"],
    "Kafka / event streaming": [r"kafka", r"nats", r"event[- ]driven", r"streaming pipelines?"],
    "JWT / auth": [r"jwt", r"oauth", r"authentication"],
    "React / Next.js": [r"react(\.js)?", r"next\.?js"],
    "TypeScript": [r"typescript"],
    "Node.js": [r"node(\.js)?", r"express"],
    "Kubernetes": [r"kubernetes", r"k8s", r"helm"],
    "AWS": [r"aws", r"amazon web services", r"sagemaker", r"lambda", r"bedrock"],
    "GCP": [r"gcp", r"google cloud", r"vertex ai", r"bigquery"],
    "Azure": [r"azure"],
    "PyTorch": [r"pytorch", r"torch"],
    "TensorFlow": [r"tensorflow", r"keras"],
    "Computer vision": [r"computer vision", r"opencv", r"image classification", r"object detection"],
    "Spark / big data": [r"spark", r"databricks", r"hadoop"],
    "Airflow / orchestration": [r"airflow", r"dagster", r"prefect"],
    "Terraform / IaC": [r"terraform", r"infrastructure as code", r"pulumi"],
    "Java": [r"java(?!script)"],
    "Go": [r"golang"],
    "Rust": [r"rust"],
    "C++": [r"c\+\+"],
    "MLOps": [r"mlops", r"model serving", r"model deployment"],
}

# KB-side evidence aliases (what proves the skill in Udit's knowledge base)
EVIDENCE_HINTS: dict[str, list[str]] = {
    "LLM applications": [r"llm", r"generative ai"],
    "AI agents": [r"agent", r"agentic", r"multi-agent"],
    "Multi-provider LLMs": [r"openai", r"anthropic", r"gemini", r"multi-provider"],
    "REST APIs": [r"rest api", r"backend api", r"fastapi"],
    "Docker": [r"docker"],
    "Machine learning": [r"machine learning", r"ml models", r"scikit-learn", r"\bml\b"],
    "LLM evaluation": [r"evaluation", r"eval"],
    "Observability / tracing": [r"langsmith", r"observability", r"tracing", r"latency tracking"],
    "Guardrails / AI safety": [r"guardrail"],
    "Kafka / event streaming": [r"kafka", r"nats", r"event-driven", r"streaming"],
    "Voice AI (STT/TTS)": [r"stt", r"tts", r"voice"],
    "MLOps": [r"deploy", r"production"],
    "Neo4j / graph DB": [r"neo4j", r"knowledge-graph", r"graphrag"],
    "MySQL / SQL": [r"mysql", r"sql", r"postgresql"],
    "Fine-tuning": [r"fine-tuning"],
}

ADJACENT: dict[str, str] = {
    "Kubernetes": "Docker / Docker Compose deployments across testing, staging and production",
    "AWS": "cloud deployments for production clients (Evenuefy, PharmaSuper.ai)",
    "GCP": "cloud deployments for production clients",
    "Azure": "cloud deployments for production clients",
    "PyTorch": "embeddings, HuggingFace and fine-tuning fundamentals",
    "TensorFlow": "scikit-learn and HuggingFace model work",
    "Terraform / IaC": "Docker Compose and GitHub Actions CI/CD",
    "Spark / big data": "Pandas/NumPy data pipelines",
    "Airflow / orchestration": "LangGraph orchestration and deferred-job pipelines",
    "MLOps": "containerised model services and evaluation workflows",
}

NICE_RE = re.compile(r"nice to have|preferred|bonus|plus\b|good to have|desirable|optional", re.I)
REQUIRED_RE = re.compile(r"required|must|requirements|qualifications|you have|you bring|minimum|essential", re.I)
YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:-|to)?\s*(\d{1,2})?\s*\+?\s*years?", re.I)
UDIT_YEARS = 3


def _alias_re(aliases: list[str]) -> re.Pattern:
    return re.compile(r"(?<![\w])(" + "|".join(aliases) + r")(?![\w])", re.I)


@dataclass
class SkillMatch:
    skill: str
    weight: float
    evidence: list[str] = field(default_factory=list)  # titles of KB chunks
    source_ids: list[str] = field(default_factory=list)


@dataclass
class JobFitResult:
    score: int
    verdict: str
    matched: list[SkillMatch]
    gaps: list[dict]
    years_required: int | None
    years_note: str | None
    narrative: str
    recommended_projects: list[str]
    source_ids: list[str]

    def as_dict(self) -> dict:
        return asdict(self)


class FitNarrative(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str


def extract_skills(jd: str) -> dict[str, float]:
    """Return {skill: weight}; weight 2.0 required, 1.5 unspecified, 1.0 nice-to-have."""
    found: dict[str, float] = {}
    section_weight = 1.5
    for raw in jd.splitlines() or [jd]:
        line = raw.strip()
        if not line:
            continue
        is_heading = len(line) < 60 and (line.endswith(":") or line.startswith("#"))
        if NICE_RE.search(line) and (is_heading or len(line) < 80):
            section_weight = 1.0
        elif REQUIRED_RE.search(line) and is_heading:
            section_weight = 2.0
        line_weight = 1.0 if NICE_RE.search(line) else section_weight
        for skill, aliases in SKILLS.items():
            if _alias_re(aliases).search(line):
                found.setdefault(skill, line_weight)
                found[skill] = max(found[skill], line_weight)
    return found


def _evidence_label(c: Chunk) -> str:
    section = c.meta.get("label") or c.meta.get("section") or c.title
    if c.id.startswith("02-experience") and ":" in section:
        role, rest = section.split(":", 1)
        company = re.split(r",|\(", rest)[0].strip()
        company = re.sub(r"\s+(Technologies|Pvt\.?|Ltd\.?|Consultant).*$", "", company)
        return f"{company} ({role.strip()})"
    return re.sub(r"\s*\(.*?\)\s*$", "", section.split(":")[0]).strip()


def _evidence(skill: str, chunks: list[Chunk]) -> tuple[list[str], list[str]]:
    pats = _alias_re(EVIDENCE_HINTS.get(skill, SKILLS[skill]))
    titles, ids = [], []
    for c in chunks:
        if pats.search(c.text) or pats.search(c.title):
            label = _evidence_label(c)
            if c.id.startswith("03-skills"):
                label = "Skills: " + label
            if label not in titles:
                titles.append(label)
                ids.append(c.id)
    # Projects and roles are stronger evidence than the skills list: order them first.
    order = sorted(range(len(titles)), key=lambda i: (ids[i].startswith(("03-skills", "01-profile")), i))
    return [titles[i] for i in order][:6], [ids[i] for i in order][:6]


def analyze(jd: str, chunks: list[Chunk], llm: LLMClient | None = None) -> JobFitResult:
    wanted = extract_skills(jd)
    matched: list[SkillMatch] = []
    gaps: list[dict] = []
    for skill, weight in sorted(wanted.items(), key=lambda kv: -kv[1]):  # stable: keeps JD order within a weight
        titles, ids = _evidence(skill, chunks)
        if titles:
            matched.append(SkillMatch(skill, weight, titles, ids))
        else:
            gap = {"skill": skill, "weight": weight, "note": "Not evidenced in the knowledge base. Worth asking Udit directly."}
            if skill in ADJACENT:
                gap["adjacent"] = ADJACENT[skill]
            gaps.append(gap)
    total = sum(wanted.values()) or 1.0
    got = sum(m.weight for m in matched)
    score = round(100 * got / total) if wanted else 0

    years_required, years_note = None, None
    ym = YEARS_RE.search(jd)
    if ym:
        years_required = int(ym.group(1))
        if years_required > UDIT_YEARS + 1:
            years_note = (
                f"The role asks for {years_required}+ years; Udit has about {UDIT_YEARS} years of hands-on industry "
                "experience, so the depth of his production work is the stronger argument."
            )
            score = max(0, score - 10)
        else:
            years_note = f"The role asks for {years_required}+ years; Udit has about {UDIT_YEARS} years of hands-on industry experience."

    verdict = "strong" if score >= 75 else "good" if score >= 55 else "partial" if score >= 35 else "limited"
    if not wanted:
        verdict = "insufficient"

    # Recommended projects: the evidence items that show up most often across matched skills.
    counts: dict[str, int] = {}
    for m in matched:
        for t, cid in zip(m.evidence, m.source_ids, strict=False):
            if cid.startswith(("04-work-projects", "05-open-source", "project:")):
                counts[t] = counts.get(t, 0) + m.weight
    recommended = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][:3]
    source_ids = sorted({i for m in matched for i in m.source_ids})

    def fallback() -> FitNarrative:
        return FitNarrative(summary=heuristic_narrative(score, verdict, matched, gaps, years_note, recommended))

    narrative = fallback().summary
    if llm is not None and wanted:
        prompt = (
            "Write a 2-3 sentence honest fit summary for a recruiter, in third person about Udit, using ONLY these facts.\n"
            f"Score: {score}/100 ({verdict}).\nMatched: {[(m.skill, m.evidence) for m in matched]}\n"
            f"Gaps: {[g['skill'] for g in gaps]}\nYears note: {years_note}\nRecommended projects: {recommended}"
        )
        narrative = llm.structured(
            system="You summarise candidate-job fit honestly. Never invent facts. Third person.",
            prompt=prompt,
            schema=FitNarrative,
            fallback=fallback,
            effort="low",
        ).summary
    return JobFitResult(score, verdict, matched, gaps, years_required, years_note, narrative, recommended, source_ids)


def heuristic_narrative(score, verdict, matched, gaps, years_note, recommended) -> str:
    if not matched and not gaps:
        return "I couldn't find concrete skill requirements in that text. Could you paste the full job description?"
    top = ", ".join(m.skill for m in matched[:5]) or "few of the listed skills"
    parts = [f"Overall this looks like a **{verdict} fit ({score}/100)**: Udit has direct evidence for {top}."]
    if recommended:
        parts.append(f"The most relevant work to discuss is {', '.join(recommended)}.")
    if gaps:
        names = ", ".join(g["skill"] for g in gaps[:4])
        parts.append(f"Honest gaps: I have no evidence of {names} in his knowledge base, so that's worth raising with him directly.")
    if years_note:
        parts.append(years_note)
    return " ".join(parts)
