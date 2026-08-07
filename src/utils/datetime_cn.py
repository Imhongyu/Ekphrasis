"""Wall-clock helpers for China (Asia/Shanghai) in ISO-8601."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

_CN = ZoneInfo("Asia/Shanghai")


def now_iso_cn() -> str:
    """Current local time in Asia/Shanghai, ISO-8601 with offset (e.g. ...+08:00)."""
    return datetime.now(_CN).isoformat(timespec="microseconds")


def utc_iso_to_cn(iso_utc: str) -> str:
    """Best-effort: parse an ISO UTC/Z string and return the same instant in Asia/Shanghai."""
    s = iso_utc.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(_CN).isoformat(timespec="microseconds")
