import json
import re
from typing import Any, Dict, Iterable, List, Optional


CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ALNUM_RE = re.compile(r"[a-zA-Z0-9]+")


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return str(text).strip().lower()


def cjk_ngrams(chars: List[str], min_n: int = 1, max_n: int = 3) -> List[str]:
    tokens: List[str] = []
    for n in range(min_n, max_n + 1):
        for i in range(0, max(0, len(chars) - n + 1)):
            tokens.append("".join(chars[i : i + n]))
    return tokens


def tokenize(text: Any) -> List[str]:
    text = normalize_text(text)
    alnum_tokens = ALNUM_RE.findall(text)
    cjk_chars = CJK_RE.findall(text)
    return alnum_tokens + cjk_ngrams(cjk_chars)


def safe_json_loads(value: Any) -> Dict[str, Any]:
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    try:
        loaded = json.loads(str(value))
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        return {}


def join_fields(values: Iterable[Any]) -> str:
    parts = [str(v).strip() for v in values if v is not None and str(v).strip()]
    return " ".join(parts)


def parse_max_price(query: str) -> Optional[float]:
    query = normalize_text(query)
    patterns = [
        r"(\d+(?:\.\d+)?)\s*元\s*(?:以内|以下|内|不超过|以下)",
        r"(?:预算|价格|价位)\s*(?:不超过|低于|小于|少于|在)?\s*(\d+(?:\.\d+)?)",
        r"(?:不超过|低于|小于|少于)\s*(\d+(?:\.\d+)?)\s*元",
    ]
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return float(match.group(1))
    return None


def contains_any(text: str, keywords: Iterable[str]) -> bool:
    text = normalize_text(text)
    return any(keyword.lower() in text for keyword in keywords)


def keyword_overlap(query: str, document: str) -> float:
    q_tokens = set(tokenize(query))
    d_tokens = set(tokenize(document))
    if not q_tokens or not d_tokens:
        return 0.0
    return len(q_tokens & d_tokens) / len(q_tokens)

