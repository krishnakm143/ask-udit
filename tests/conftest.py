import os

os.environ["LLM_OFFLINE"] = "1"  # tests never call a live LLM, even when a local .env holds a key

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from askudit.api import create_app
from askudit.config import PROJECT_ROOT, Settings
from askudit.service import AgentService
from askudit.store import Store


def fake_email(user: str) -> str:
    """Build synthetic addresses at runtime so no literal email address lives in the repo."""
    return f"{user}{chr(64)}example.org"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return replace(
        Settings(),
        force_offline=True,
        ingest_sibling_readmes=False,  # deterministic: only knowledge/*.md
        db_path=tmp_path / "test.db",
        knowledge_dir=PROJECT_ROOT / "knowledge",
        offline_stream_delay_ms=0,
        admin_token="test-admin-token",
        log_leads=False,
    )


@pytest.fixture()
def service(settings: Settings) -> AgentService:
    return AgentService(settings, store=Store(settings.db_path), offline_delay_ms=0)


@pytest.fixture()
def client(settings: Settings, service: AgentService) -> TestClient:
    return TestClient(create_app(settings, service))
