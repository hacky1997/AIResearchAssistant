"""
tests/test_api.py

Tests for the FastAPI layer.

All Supabase and Redis calls are mocked.
Tests verify HTTP contracts — status codes, response shapes, error handling.
"""

from __future__ import annotations

import sys
from pathlib import Path
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Patch external services before importing the app
# ---------------------------------------------------------------------------

# We patch at the module level so the app never tries to connect
with patch("api.session._get_redis"), \
     patch("api.session._get_supabase"), \
     patch("api.pipeline_state._get_redis"), \
     patch("api.pipeline_state._get_supabase"), \
     patch("api.pipeline_store._get_supabase"):

    from api.main import app

client = TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def test_health_returns_200():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Session creation
# ---------------------------------------------------------------------------

@patch("api.session._get_redis")
@patch("api.session._get_supabase")
def test_create_session_returns_session_id(mock_db, mock_redis, monkeypatch):
    monkeypatch.setenv("SESSION_ENCRYPTION_KEY", _generate_fernet_key())

    # Mock Redis setex
    mock_r = MagicMock()
    mock_redis.return_value = mock_r

    # Mock Supabase insert
    mock_table = MagicMock()
    mock_table.insert.return_value.execute.return_value = MagicMock(data=[{}])
    mock_db.return_value.table.return_value = mock_table

    r = client.post("/session", json={
        "openai_api_key": "sk-test1234567890abcdef",
    })
    assert r.status_code == 201
    body = r.json()
    assert "session_id" in body
    assert len(body["session_id"]) == 36   # UUID format


@patch("api.session._get_redis")
@patch("api.session._get_supabase")
def test_create_session_rejects_bad_key(mock_db, mock_redis, monkeypatch):
    monkeypatch.setenv("SESSION_ENCRYPTION_KEY", _generate_fernet_key())
    r = client.post("/session", json={"openai_api_key": "not-a-valid-key"})
    assert r.status_code == 422   # Pydantic validation error


# ---------------------------------------------------------------------------
# Pipeline start
# ---------------------------------------------------------------------------

@patch("api.main.session_exists")
@patch("api.main.create_pipeline")
@patch("api.main.increment_pipeline_count")
def test_start_pipeline_with_topic(mock_inc, mock_create, mock_exists):
    mock_exists.return_value = True
    mock_create.return_value = "pipe-123"

    r = client.post("/pipeline", json={
        "session_id": "sess-abc",
        "topic": "fine-tuning LLaMA for clinical NLP tasks",
    })
    assert r.status_code == 201
    body = r.json()
    assert body["pipeline_id"] == "pipe-123"
    assert body["status"] == "running"


@patch("api.main.session_exists")
@patch("api.main.create_pipeline")
@patch("api.main.increment_pipeline_count")
def test_start_pipeline_without_topic(mock_inc, mock_create, mock_exists):
    mock_exists.return_value = True
    mock_create.return_value = "pipe-456"

    r = client.post("/pipeline", json={"session_id": "sess-abc"})
    assert r.status_code == 201
    body = r.json()
    assert "suggestions" in body["message"].lower()


@patch("api.main.session_exists")
def test_start_pipeline_bad_session(mock_exists):
    mock_exists.return_value = False
    r = client.post("/pipeline", json={
        "session_id": "nonexistent-session",
        "topic": "some topic",
    })
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# Pipeline status
# ---------------------------------------------------------------------------

@patch("api.main.get_pipeline_status")
def test_poll_pipeline_status(mock_status):
    from datetime import datetime, timezone
    mock_status.return_value = {
        "pipeline_id": "pipe-123",
        "status": "running",
        "current_stage": "literature_search",
        "progress_pct": 15,
        "stages": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    r = client.get("/pipeline/pipe-123/status")
    assert r.status_code == 200
    assert r.json()["pipeline_id"] == "pipe-123"


@patch("api.main.get_pipeline_status")
def test_poll_missing_pipeline(mock_status):
    mock_status.side_effect = ValueError("Pipeline not found")
    r = client.get("/pipeline/bad-id/status")
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# HITL review
# ---------------------------------------------------------------------------

@patch("api.pipeline_store.get_pipeline_meta")
@patch("api.pipeline_store.save_hitl_decision")
@patch("api.main.advance_stage")
def test_hitl_approve(mock_advance, mock_save, mock_meta):
    mock_meta.return_value = {"session_id": "s1", "generate_ppt": False}
    r = client.post("/pipeline/pipe-123/hitl-review", json={
        "pipeline_id": "pipe-123",
        "action": "approve",
    })
    assert r.status_code == 200
    assert r.json()["action_recorded"] == "approve"


@patch("api.pipeline_store.save_hitl_decision")
@patch("api.main.fail_pipeline")
def test_hitl_reject(mock_fail, mock_save):
    r = client.post("/pipeline/pipe-123/hitl-review", json={
        "pipeline_id": "pipe-123",
        "action": "reject",
        "rejection_reason": "Methodology section is wrong.",
    })
    assert r.status_code == 200
    assert r.json()["action_recorded"] == "reject"
    mock_fail.assert_called_once()


def test_hitl_invalid_action():
    r = client.post("/pipeline/pipe-123/hitl-review", json={
        "pipeline_id": "pipe-123",
        "action": "maybe",   # not in the allowed set
    })
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Outputs — only available when pipeline is complete
# ---------------------------------------------------------------------------

@patch("api.main.get_pipeline_status")
@patch("api.pipeline_store.get_pipeline_outputs")
def test_outputs_only_when_complete(mock_outputs, mock_status):
    mock_status.return_value = {
        "pipeline_id": "pipe-123",
        "status": "running",   # not completed
        "current_stage": "latex_draft",
        "progress_pct": 60,
        "stages": [],
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    r = client.get("/pipeline/pipe-123/outputs")
    assert r.status_code == 400
    assert "not yet complete" in r.json()["detail"]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _generate_fernet_key() -> str:
    from cryptography.fernet import Fernet
    return Fernet.generate_key().decode()
