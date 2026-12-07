"""Parse the agent's response into its MLAgentBench entries.

The format is MLAgentBench's: each entry starts on its own line as
``<Entry name>:`` and runs until the next entry name. Two tweaks for open
models. A ``<think>...</think>`` block is split off and kept as reasoning, and
markdown decoration around entry names (``**Thought:**``, ``### Action:``) is
accepted.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Tuple

ENTRIES = [
    "Reflection",
    "Research Plan and Status",
    "Fact Check",
    "Thought",
    "Action",
    "Action Input",
]

_THINK = re.compile(r"<(think|thought)>(.*?)</\1>", re.S)


class FormatError(Exception):
    pass


def split_think(text: str) -> Tuple[str, str]:
    reasoning = "\n".join(m[1].strip() for m in _THINK.findall(text))
    text = _THINK.sub("", text)
    # A response cut off inside an unclosed think/thought block has no answer in it.
    for tag in ("<think>", "<thought>"):
        if tag in text:
            head, _, tail = text.partition(tag)
            reasoning = (reasoning + "\n" + tail).strip()
            text = head
    return text.strip(), reasoning


def parse_entries(text: str, entries: List[str] = ENTRIES) -> Dict[str, str]:
    names = "|".join(re.escape(e) for e in sorted(entries, key=len, reverse=True))
    header = re.compile(rf"^[ \t#*_>-]*({names})[ \t*_]*:[ \t*_]*", re.M)
    found = list(header.finditer(text))
    out: Dict[str, str] = {}
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(text)
        name = m.group(1)
        if name not in out:  # first occurrence wins, as in MLAgentBench
            out[name] = text[m.end():end].strip()
    # The model sometimes writes its own fake observation after the action.
    if "Action Input" in out:
        out["Action Input"] = re.split(r"\n\s*Observation\s*:", out["Action Input"])[0].strip()
    missing = [e for e in entries if e not in out]
    if missing:
        raise FormatError("missing entries: " + ", ".join(missing))
    return out


def parse_action_input(raw: str) -> Dict:
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1:
        raise FormatError("Action Input is not a JSON object")
    try:
        obj = json.loads(s[start:end + 1])
    except json.JSONDecodeError as e:
        raise FormatError(f"Action Input is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise FormatError("Action Input must be a JSON object")
    return obj
