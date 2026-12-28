"""Archive one launch at a time. Only the samples array is compressed."""

from __future__ import annotations

import base64
import hashlib
import json
import zlib

ENCODING = "json+zlib+base64"
MAX_BYTES = 16 << 20  # uncompressed JSON bytes per launch


def encode(trace: dict) -> dict:
    """Keep the header readable and hash the exact UTF-8 JSON before compression."""
    rows = trace["samples"]
    if not isinstance(rows, list):
        raise ValueError("expected a sample list")
    raw = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > MAX_BYTES:
        raise ValueError("oversized trace")
    payload = {
        "encoding": ENCODING,
        "count": len(rows),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "data": base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"),
    }
    return {**trace, "samples": payload}


def decode(record: dict) -> dict:
    """Accept one complete stream, bounded even when the length field is false."""
    payload = record["samples"]
    if not isinstance(payload, dict) or payload.get("encoding") != ENCODING:
        raise ValueError("unknown sample encoding")
    size, text = payload.get("bytes"), payload.get("data")
    if type(size) is not int or not 2 <= size <= MAX_BYTES:
        raise ValueError("invalid sample size")
    if not isinstance(text, str) or len(text) > 2 * MAX_BYTES:
        raise ValueError("invalid sample payload")
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(base64.b64decode(text, validate=True), size + 1)
    except zlib.error as exc:
        raise ValueError("corrupt sample stream") from exc
    if len(raw) != size or not stream.eof or stream.unused_data:
        raise ValueError("incomplete, trailing or oversized sample data")
    if hashlib.sha256(raw).hexdigest() != payload.get("sha256"):
        raise ValueError("sample digest mismatch")
    rows = json.loads(raw)
    count = payload.get("count")
    if not isinstance(rows, list) or type(count) is not int or len(rows) != count:
        raise ValueError("sample count mismatch")
    return {**record, "samples": rows}
