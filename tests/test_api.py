import json

from conftest import fake_email


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["mode"] == "offline"
    assert body["dependencies"]["database"] == "ok" and body["dependencies"]["knowledge_chunks"] > 20


def test_sse_stream_protocol(client):
    r = client.post("/api/chat", json={"message": "What has Udit built with LangGraph?", "session_id": "sse-session-1"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done"
    assert "token" in kinds and "node" in kinds
    assert all(k == d["type"] for k, d in events)
    streamed = "".join(d["text"] for k, d in events if k == "token")
    done = events[-1][1]
    assert streamed.strip() == done["answer"].strip()
    assert done["sources"] and all({"id", "title", "label"} <= set(s) for s in done["sources"])
    assert [t["node"] for t in done["trace"]][0] == "input_guard"


def test_sse_emits_tool_events_for_job_fit(client):
    from askudit.config import PROJECT_ROOT

    jd = (PROJECT_ROOT / "data/sample_jds/applied-ml-rag.txt").read_text()
    events = parse_sse(client.post("/api/chat", json={"message": jd}).text)
    tool_events = [d for k, d in events if k == "tool"]
    assert any(d["name"] == "analyze_job_fit" and d.get("label") == "Checking job fit…" for d in tool_events)


def test_sync_chat_and_suggestions(client):
    r = client.post("/api/chat/sync", json={"message": "Where is he based?", "session_id": "sync-session-1"})
    assert r.status_code == 200 and "Vadodara" in r.json()["answer"]
    sugg = client.get("/api/suggestions").json()["suggestions"]
    assert len(sugg) == 4 and "How can I contact him?" in sugg


def test_request_validation_and_size_limits(client):
    assert client.post("/api/chat/sync", json={"message": ""}).status_code == 422
    assert client.post("/api/chat/sync", json={"message": "hi", "session_id": "bad id!"}).status_code == 422
    big = "x" * 40_000
    assert client.post("/api/chat/sync", content=json.dumps({"message": big}),
                       headers={"content-type": "application/json"}).status_code == 413


def test_leads_endpoint_validation_and_honeypot(client, service):
    assert client.post("/api/leads", json={"name": "Ana", "email": "nope"}).status_code == 422
    ok = client.post("/api/leads", json={"name": "Ana Lima", "email": fake_email("ana"), "company": "Contoso"})
    assert ok.status_code == 201 and ok.json()["ok"]
    bot = client.post("/api/leads", json={"name": "Bot", "email": fake_email("bot"), "website": "spam.example"})
    assert bot.status_code == 201
    assert [lead["name"] for lead in service.store.leads()] == ["Ana Lima"]


def test_admin_requires_bearer_token(client):
    for path in ["/admin/api/stats", "/admin/api/leads", "/admin/api/conversations"]:
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
    client.post("/api/chat/sync", json={"message": "hello"})
    h = {"Authorization": "Bearer test-admin-token"}
    stats = client.get("/admin/api/stats", headers=h).json()
    assert stats["conversations"] >= 1 and stats["mode"] == "offline"
    convs = client.get("/admin/api/conversations", headers=h).json()["conversations"]
    assert convs[0]["messages"][1]["trace"]  # per-node timings stored for the admin waterfall


def test_rate_limit_returns_429(settings, service):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from askudit.api import create_app

    c = TestClient(create_app(replace(settings, rate_limit_ip_burst=2, rate_limit_ip_per_min=1), service))
    codes = [c.post("/api/chat/sync", json={"message": "hi"}).status_code for _ in range(4)]
    assert codes[:2] == [200, 200] and codes[-1] == 429


def test_graph_endpoint_and_static_pages(client):
    assert "output_guard" in client.get("/api/graph").text
    assert "Ask Udit" in client.get("/").text
    assert client.get("/widget.js").headers["content-type"].startswith("application/javascript")
    assert client.get("/admin").status_code == 200


def test_cors_allows_netlify_origin(client):
    r = client.options("/api/chat", headers={"Origin": "https://some-site.netlify.app", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "https://some-site.netlify.app"
    r = client.options("/api/chat", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers
