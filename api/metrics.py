"""
api/metrics.py

Lightweight metrics for monitoring. No Prometheus required.

GET /metrics/summary returns:
  - Active pipeline counts by status
  - Redis connectivity
  - Supabase connectivity
  - Process uptime

Poll from UptimeRobot (free) or Grafana Cloud JSON datasource.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

_START_TIME = time.time()


def get_metrics_summary() -> dict:
    metrics: dict = {
        "uptime_seconds": round(time.time() - _START_TIME),
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "pipelines":      {},
        "redis":          {"status": "unknown"},
        "supabase":       {"status": "unknown"},
    }

    # Redis ping
    try:
        import redis as redis_lib
        r = redis_lib.from_url(
            os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
            decode_responses=True,
            socket_connect_timeout=2,
        )
        r.ping()
        metrics["redis"] = {"status": "ok"}
    except Exception as e:
        metrics["redis"] = {"status": "error", "detail": str(e)[:80]}

    # Supabase pipeline stats
    try:
        from supabase import create_client
        db = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_KEY"],
        )
        for status in ("running", "completed", "failed", "waiting_for_human", "pending"):
            result = (
                db.table("pipelines")
                .select("pipeline_id", count="exact")
                .eq("status", status)
                .execute()
            )
            metrics["pipelines"][status] = result.count or 0
        metrics["supabase"] = {"status": "ok"}
    except Exception as e:
        metrics["supabase"] = {"status": "error", "detail": str(e)[:80]}

    return metrics
