import meteorjson

# sgl-model-gateway forwards at most 2 KB of an upstream error body; keep the
# encoded message well under that so the client still gets valid JSON.
_MAX_VALIDATION_MESSAGE_BYTES = 1024


def validation_error_message(raw_errors) -> str:
    """Short ``loc: msg`` digest of request validation errors.

    Never echoes ``input``: for a chat request that is the whole message list,
    once per Union branch, and stringifying it stalls the HTTP event loop that
    also streams tokens. Union branch tags are dropped from ``loc`` and the
    deepest locations come first, since they name the field that failed.
    """
    depth_by_text = {}
    for err in raw_errors or []:
        loc = [
            str(p)[:64]
            for p in err.get("loc") or ()
            if p != "body" and not str(p).endswith("]")
        ]
        msg = (err.get("msg") or "").strip()[:200]
        text = f"{'.'.join(loc)}: {msg}" if loc else msg
        if text:
            depth_by_text.setdefault(text, len(loc))
    parts = sorted(depth_by_text, key=depth_by_text.get, reverse=True)
    message = "; ".join(parts) or "Invalid request"
    if len(meteorjson.dumps(message)) > _MAX_VALIDATION_MESSAGE_BYTES:
        message = message[:_MAX_VALIDATION_MESSAGE_BYTES]
        while len(meteorjson.dumps(message + "…")) > _MAX_VALIDATION_MESSAGE_BYTES:
            message = message[: len(message) * 9 // 10]
        message += "…"
    return message
