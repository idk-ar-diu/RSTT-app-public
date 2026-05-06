import re

from .config import merged_defaults


def parse_rewrite_rules(raw: str) -> list[tuple[str, str]]:
    rules = []
    for line in (raw or "").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if "->" in text:
            left, right = text.split("->", 1)
        elif "=" in text:
            left, right = text.split("=", 1)
        else:
            continue
        left = left.strip()
        right = right.strip()
        if left:
            rules.append((left, right))
    return rules


def apply_rewrite_rules(text: str, rules: list[tuple[str, str]]) -> str:
    result = text or ""
    for old, new in rules:
        result = result.replace(old, new)
    return result


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def collapse_repeated_phrases(text: str, *, max_window: int = 12) -> str:
    tokens = normalize_whitespace(text).split(" ")
    if not tokens:
        return ""

    collapsed: list[str] = []
    i = 0
    while i < len(tokens):
        max_size = min(max_window, len(tokens) - i)
        matched = False
        for size in range(max_size, 0, -1):
            chunk = tokens[i : i + size]
            repeats = 1
            j = i + size
            while j + size <= len(tokens) and tokens[j : j + size] == chunk:
                repeats += 1
                j += size
            if repeats > 1:
                collapsed.extend(chunk)
                i = j
                matched = True
                break
        if matched:
            continue
        collapsed.append(tokens[i])
        i += 1
    return " ".join(collapsed)


def remove_duplicate_neighbors(items: list[str]) -> list[str]:
    cleaned: list[str] = []
    last_key = ""
    for item in items:
        text = normalize_whitespace(item)
        if not text:
            continue
        key = text.casefold()
        if key == last_key:
            continue
        cleaned.append(text)
        last_key = key
    return cleaned


def normalize_output_text(text: str, *, ensure_uppercase: bool, ensure_period: bool) -> str:
    normalized = normalize_whitespace(text)
    normalized = collapse_repeated_phrases(normalized)
    if not normalized:
        return ""
    if ensure_uppercase:
        normalized = normalized[:1].upper() + normalized[1:]
    if ensure_period and normalized[-1] not in ".!?":
        normalized = f"{normalized}."
    return normalized


def finalize_output_text(text: str, *, rewrite_rules, ensure_uppercase: bool, ensure_period: bool) -> str:
    rewritten = apply_rewrite_rules(text, rewrite_rules or [])
    return normalize_output_text(
        rewritten,
        ensure_uppercase=ensure_uppercase,
        ensure_period=ensure_period,
    )


def trim_history(items: list[str], limit: int) -> list[str]:
    return list(items[: max(1, int(limit or merged_defaults()["history_limit"]))])
