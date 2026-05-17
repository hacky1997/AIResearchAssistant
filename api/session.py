"""
api/session.py

Session management for the research assistant.

Responsibilities:
  - Create sessions tied to a session_id (UUID)
  - Encrypt user API keys with Fernet — never stored in plaintext
  - Store session metadata in Supabase (PostgreSQL)
  - Cache active sessions in Upstash Redis (TTL: 2 hours)
  - Retrieve and decrypt keys when pipeline needs them
  - Delete sessions and all associated keys on expiry or user request

Security rules:
  - API keys are encrypted with a server-side Fernet key (set in env)
  - Keys are NEVER logged, NEVER returned in API responses
  - Redis TTL ensures stale sessions auto-expire
  - If Redis misses, fall back to Supabase — never fail silently
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

import redis
from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Config — loaded from environment
# ---------------------------------------------------------------------------

def _get_fernet() -> Fernet:
    key = os.environ.get("SESSION_ENCRYPTION_KEY")
    if not key:
        raise RuntimeError(
            "SESSION_ENCRYPTION_KEY not set. "
            "Generate one with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
        )
    return Fernet(key.encode())


def _get_redis() -> redis.Redis:
    url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    return redis.from_url(url, decode_responses=True)


def _get_supabase():
    """Returns a Supabase client. Imported lazily to keep startup fast."""
    from supabase import create_client
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_KEY"]   # service key — not the anon key
    return create_client(url, key)


# ---------------------------------------------------------------------------
# Data model for what lives in Redis / Supabase
# ---------------------------------------------------------------------------

class SessionData(BaseModel):
    session_id: str
    created_at: str                          # ISO format
    pipeline_count: int = 0
    # Encrypted blobs — never raw strings
    openai_key_enc: str
    anthropic_key_enc: Optional[str] = None
    mistral_key_enc: Optional[str]   = None


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def create_session(
    openai_api_key: str,
    anthropic_api_key: Optional[str] = None,
    mistral_api_key: Optional[str] = None,
) -> str:
    """
    Creates a new session. Encrypts all keys. Stores in Redis + Supabase.
    Returns the session_id.
    """
    fernet = _get_fernet()
    session_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    data = SessionData(
        session_id=session_id,
        created_at=now,
        openai_key_enc=fernet.encrypt(openai_api_key.encode()).decode(),
        anthropic_key_enc=(
            fernet.encrypt(anthropic_api_key.encode()).decode()
            if anthropic_api_key else None
        ),
        mistral_key_enc=(
            fernet.encrypt(mistral_api_key.encode()).decode()
            if mistral_api_key else None
        ),
    )

    # Write to Redis (primary, fast path) — TTL 2 hours
    r = _get_redis()
    r.setex(
        f"session:{session_id}",
        7200,   # 2 hours in seconds
        data.model_dump_json(),
    )

    # Write to Supabase (durable fallback)
    db = _get_supabase()
    db.table("sessions").insert({
        "session_id": session_id,
        "created_at": now,
        "pipeline_count": 0,
        "openai_key_enc": data.openai_key_enc,
        "anthropic_key_enc": data.anthropic_key_enc,
        "mistral_key_enc": data.mistral_key_enc,
    }).execute()

    return session_id


def get_session(session_id: str) -> SessionData:
    """
    Retrieves a session. Checks Redis first, falls back to Supabase.
    Raises ValueError if session not found or expired.
    """
    # Try Redis first
    r = _get_redis()
    raw = r.get(f"session:{session_id}")

    if raw:
        return SessionData.model_validate_json(raw)

    # Redis miss — check Supabase
    db = _get_supabase()
    result = db.table("sessions").select("*").eq("session_id", session_id).execute()

    if not result.data:
        raise ValueError(f"Session '{session_id}' not found or expired.")

    row = result.data[0]
    data = SessionData(
        session_id=row["session_id"],
        created_at=row["created_at"],
        pipeline_count=row["pipeline_count"],
        openai_key_enc=row["openai_key_enc"],
        anthropic_key_enc=row.get("anthropic_key_enc"),
        mistral_key_enc=row.get("mistral_key_enc"),
    )

    # Restore Redis cache (TTL 2 hours from now)
    r.setex(f"session:{session_id}", 7200, data.model_dump_json())
    return data


def get_api_keys(session_id: str) -> dict[str, Optional[str]]:
    """
    Returns decrypted API keys for a session.
    Called by pipeline workers — NOT by API response handlers.

    Returns:
        {
            "openai": "sk-...",
            "anthropic": "sk-ant-..." or None,
            "mistral": "..." or None,
        }
    """
    fernet = _get_fernet()
    data = get_session(session_id)

    def _decrypt(enc: Optional[str]) -> Optional[str]:
        if not enc:
            return None
        try:
            return fernet.decrypt(enc.encode()).decode()
        except InvalidToken:
            raise ValueError("API key decryption failed. Session may be corrupted.")

    return {
        "openai":    _decrypt(data.openai_key_enc),
        "anthropic": _decrypt(data.anthropic_key_enc),
        "mistral":   _decrypt(data.mistral_key_enc),
    }


def increment_pipeline_count(session_id: str) -> None:
    """Called when a new pipeline starts under this session."""
    # Update Supabase
    db = _get_supabase()
    session = get_session(session_id)
    new_count = session.pipeline_count + 1
    db.table("sessions").update({"pipeline_count": new_count}).eq("session_id", session_id).execute()

    # Update Redis
    r = _get_redis()
    session.pipeline_count = new_count
    ttl = r.ttl(f"session:{session_id}")
    if ttl > 0:
        r.setex(f"session:{session_id}", ttl, session.model_dump_json())


def delete_session(session_id: str) -> None:
    """
    Hard delete — removes session from both Redis and Supabase.
    Called on user logout or explicit deletion.
    """
    r = _get_redis()
    r.delete(f"session:{session_id}")

    db = _get_supabase()
    db.table("sessions").delete().eq("session_id", session_id).execute()


def session_exists(session_id: str) -> bool:
    """Fast existence check used as a middleware guard."""
    r = _get_redis()
    if r.exists(f"session:{session_id}"):
        return True
    # Fall back to Supabase
    try:
        get_session(session_id)
        return True
    except ValueError:
        return False
