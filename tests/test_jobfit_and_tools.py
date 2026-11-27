import json

from conftest import fake_email

from askudit.config import PROJECT_ROOT
from askudit.jobfit import analyze, extract_skills

JDS = PROJECT_ROOT / "data" / "sample_jds"


def test_skill_extraction_weights():
    skills = extract_skills("Requirements:\n- Python and LangGraph\nNice to have:\n- Kubernetes")
    assert skills["Python"] == 2.0 and skills["LangGraph"] == 2.0 and skills["Kubernetes"] == 1.0


def test_jobfit_scores_strong_and_partial(service):
    strong = analyze((JDS / "genai-engineer.txt").read_text(), service.kb.chunks)
    weak = analyze((JDS / "senior-ml-platform.txt").read_text(), service.kb.chunks)
    assert strong.score >= 75 and strong.verdict == "strong"
    assert weak.score < strong.score and weak.verdict in {"partial", "limited"}
    assert any(g["skill"] == "Kubernetes" for g in weak.gaps)
    assert weak.years_required == 6 and "about 3 years" in weak.years_note
    lg = next(m for m in strong.matched if m.skill == "LangGraph")
    assert any("Mori" in e or "Reyna" in e for e in lg.evidence)  # evidence points at real projects


def test_lead_validation_and_storage(service):
    res, err = service.executor.run("capture_lead", {"name": "Ana Lima", "email": "not-an-email"})
    assert err and res["error"] == "invalid tool input"
    payload = json.dumps({"name": "Ana Lima", "email": fake_email("Ana").replace("example", "Example"), "company": "Contoso"})
    res, err = service.executor.run("capture_lead", payload)  # raw JSON string, as a model would send it
    assert not err and res["ok"]
    leads = service.store.leads()
    assert leads[0]["email"] == fake_email("ana") and leads[0]["company"] == "Contoso"


def test_tool_input_validation_rejects_extra_fields(service):
    res, err = service.executor.run("search_knowledge", {"query": "rag", "evil": 1})
    assert err
    res, err = service.executor.run("nope", {})
    assert err and "unknown tool" in res["error"]


def test_get_project_fuzzy(service):
    res, err = service.executor.run("get_project", {"name": "loopmind"})
    assert not err and res["found"] and res["name"].startswith("LoopMind")
    res, _ = service.executor.run("get_project", {"name": "zzz unknown"})
    assert res["found"] is False and res["known_projects"]


def test_contact_and_call_tools(service):
    links, _ = service.executor.run("get_contact_links", {})
    assert "linkedin.com/in/udit-mishra" in links["links"]["linkedin"]
    call, _ = service.executor.run("suggest_call", {})
    assert call == {"booking_url": "set BOOKING_URL", "configured": False}
