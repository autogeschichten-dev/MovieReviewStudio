"""Local execution reports with rational timing and credential redaction."""
from datetime import datetime, timezone
from re import sub
from uuid import uuid4

from .planning import record

VERSION = "3.9.2"


def redact(message):
    text = str(message)
    text = sub(r"(?i)([?&](?:api_key|apikey|access_token)=)[^&\s'\"]+", r"\1[redacted]", text)
    text = sub(r"(?i)(bearer\s+)[^\s'\",]+", r"\1[redacted]", text)
    return text


def start(cache, source_key, mode, operation, **details):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = cache / f"session-{stamp}-{uuid4().hex[:8]}.jsonl"
    record(path, version=VERSION, source_key=source_key, workflow=mode, operation=operation, **details)
    return path
