"""Small, dependency-free safety helpers applied around model calls."""

import re
from html import escape

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
]


def redact_secrets(text: str) -> str:
    """Mask common credential formats before text reaches a model or a log."""
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def wrap_untrusted(text: str, *, source: str, tag: str = "document") -> str:
    """Mark content as data, and escape it so it cannot close its own tag."""
    body = escape(redact_secrets(text), quote=False)
    return f'<{tag} source="{escape(source)}">\n{body}\n</{tag}>'
