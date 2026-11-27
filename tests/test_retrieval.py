from askudit.config import PROJECT_ROOT
from askudit.knowledge import KnowledgeBase, chunk_markdown, load_project_readmes, summarise_readme
from askudit.retrieval import HybridRetriever, tokenize


def test_chunking_by_heading_and_labelled_bullets():
    kb = KnowledgeBase.load(PROJECT_ROOT / "knowledge", ingest_readmes=False)
    ids = {c.id for c in kb.chunks}
    assert "04-work-projects#mori-ai-ai-longevity-companion-reyna-solutions" in ids
    assert "03-skills#llm-and-agentic-ai" in ids  # skills list split per labelled bullet
    assert any(c.meta.get("dir") == "finagent-research" for c in kb.chunks)
    # experience bullets (unlabelled prose) stay together with their role heading
    reyna = kb.by_id("02-experience#ai-engineer-reyna-solutions-vadodara-oct-2026-pr")
    assert reyna is not None and "Mori AI" in reyna.text and "Oct 2026" in reyna.title


def test_tokenizer_splits_compound_terms():
    toks = tokenize("Kafka/NATS multi-agent pipelines")
    assert {"kafka", "nats", "multi", "agent"} <= set(toks)


def test_hybrid_search_ranks_relevant_chunks(service):
    hits = service.retriever.search("LoopMind memory backend with HNSW retrieval", k=3)
    assert hits[0].chunk.id.startswith("04-work-projects#loopmind")
    assert service.retriever.search("favourite pizza topping") == []


def test_readme_ingestion_summarises_and_filters(tmp_path):
    proj = tmp_path / "demo-proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text("[project]\nname='x'\n")
    (proj / "README.md").write_text("# Demo Proj\n[![CI](x)](y)\n\nA hybrid retrieval demo.\n```\ncode\n```\n- Feature one\n")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "README.md").write_text("# Notes\nnot a project\n")
    chunks = load_project_readmes(tmp_path, github_url="https://github.com/krishnakm143", allowed=set())
    assert [c.id for c in chunks] == ["project:demo-proj"]
    assert "hybrid retrieval" in chunks[0].text and "code" not in chunks[0].text
    assert chunks[0].url.endswith("/demo-proj")
    title, summary = summarise_readme("# T\n<p>x</p>\nBody text.")
    assert title == "T" and summary == "Body text."


def test_chunk_ids_unique():
    md = "# A\n## Same\ntext one\n## Same\ntext two\n"
    ids = [c.id for c in chunk_markdown(md, "x.md")]
    assert len(ids) == len(set(ids))


def test_kb_overview_is_byte_stable():
    a = KnowledgeBase.load(PROJECT_ROOT / "knowledge", ingest_readmes=False).overview()
    b = KnowledgeBase.load(PROJECT_ROOT / "knowledge", ingest_readmes=False).overview()
    assert a == b and HybridRetriever  # cache-friendly system prompt
