"""Versioned prompts, stored as files named <name>.v<version>.md."""

import re
from dataclasses import dataclass
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    text: str


def load_prompt(name: str, version: int | None = None) -> Prompt:
    """Load one version of a prompt, or the newest when no version is given."""
    versions = {
        int(match.group(1)): path
        for path in _PROMPTS_DIR.glob(f"{name}.v*.md")
        if (match := re.search(r"\.v(\d+)\.md$", path.name))
    }
    if not versions:
        raise FileNotFoundError(f"No prompt named {name!r} in {_PROMPTS_DIR}")
    chosen = max(versions) if version is None else version
    if chosen not in versions:
        raise FileNotFoundError(f"Prompt {name!r} has no version {chosen}")
    return Prompt(name, chosen, versions[chosen].read_text(encoding="utf-8").strip())
