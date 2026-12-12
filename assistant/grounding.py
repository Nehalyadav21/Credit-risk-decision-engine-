"""Grounding check: every number in the assistant's answer must come from a tool result
(or the user's own question). Answers that fail are replaced, not shown.
"""
import json
import re

NUM = re.compile(r"(?<![\w.])([-−]?\$?\d[\d,]*(?:\.\d+)?)\s*(%|[kKmMbB](?![a-zA-Z])|bn|pp| points?)?")


def _walk(obj):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, str):
        for m in NUM.finditer(obj):
            v = parse(m)
            if v is not None:
                yield from v
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)


def parse(m: re.Match):
    """Return the candidate numeric values a matched token could stand for."""
    raw, unit = m.group(1), (m.group(2) or "").strip().lower()
    txt = raw.replace("$", "").replace(",", "").replace("−", "-")
    try:
        v = float(txt)
    except ValueError:
        return None
    decimals = len(txt.split(".")[1]) if "." in txt else 0
    if unit == "%":
        return [(v / 100, 0.5 * 10 ** -decimals / 100), (v, 0.5 * 10 ** -decimals)]
    if unit == "k":
        return [(v * 1e3, 0.5 * 10 ** -decimals * 1e3)]
    if unit == "m":
        return [(v * 1e6, 0.5 * 10 ** -decimals * 1e6)]
    if unit in ("b", "bn"):
        return [(v * 1e9, 0.5 * 10 ** -decimals * 1e9)]
    return [(v, 0.5 * 10 ** -decimals)]


def allowed_values(tool_results: list, question: str = "") -> list[float]:
    vals = []
    for item in list(_walk(tool_results)) + list(_walk(question)):
        if isinstance(item, tuple):
            vals.append(item[0])
        else:
            vals.append(item)
    # A share (0.833) may be written as a plain percentage figure (83.3).
    vals += [v * 100 for v in vals if 0 <= abs(v) <= 1]
    return vals


def ungrounded_numbers(answer: str, tool_results: list, question: str = "") -> list[str]:
    allowed = allowed_values(tool_results, question)
    bad = []
    for m in NUM.finditer(answer):
        cands = parse(m)
        if not cands:
            continue
        # Plain list markers and single-digit counts ("3 reasons") are not claims.
        if m.group(2) is None and re.fullmatch(r"\d", m.group(1)):
            continue
        if not any(abs(a - v) <= tol + 1e-9 for v, tol in cands for a in allowed):
            bad.append(m.group(0).strip())
    return bad


def dumps(obj) -> str:
    return json.dumps(obj, default=str)
