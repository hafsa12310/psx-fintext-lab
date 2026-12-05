"""Text cleaning shared by all models."""

from __future__ import annotations

import re

BOILERPLATE = [
    r"the general manager",
    r"pakistan stock exchange (?:limited|ltd\.?)",
    r"stock exchange building",
    r"stock exchange road",
    r"dear sirs?(?:\s*/\s*madam)?",
    r"yours (?:faithfully|sincerely|truly)",
    r"for and on behalf of",
    r"company secretary",
]
_BOILERPLATE_RE = re.compile("|".join(f"(?:{p})" for p in BOILERPLATE), flags=re.IGNORECASE)
_SPACES_RE = re.compile(r"\s+")


def strip_boilerplate(text: str) -> str:
    """Remove standard letter phrases and collapse whitespace."""
    text = _BOILERPLATE_RE.sub(" ", str(text))
    return _SPACES_RE.sub(" ", text).strip()
