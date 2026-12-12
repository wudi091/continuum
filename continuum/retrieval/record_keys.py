from __future__ import annotations

import re
from collections.abc import Iterable
from unicodedata import normalize


_LEXEME = re.compile(r"[a-z0-9]+(?:[-_./:][a-z0-9]+)*", re.IGNORECASE | re.ASCII)


def key_candidates(text: str) -> tuple[str, ...]:
    text = normalize("NFKC", text)
    words = [match.span() for match in _LEXEME.finditer(text)]
    adjacent = [(start, after) for (start, end), (before, after) in zip(words, words[1:])
                if text[end:before].isspace()]
    values = (text[a:b] for a, b in sorted(words + adjacent))
    return tuple(dict.fromkeys(value for value in values
                               if any(char.isdecimal() for char in value) and any(char.isalpha() for char in value)))


def _canonical(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().split())


def validated_keys(question: str, values: Iterable[str]) -> frozenset[str]:
    return frozenset(map(_canonical, values)) & frozenset(map(_canonical, key_candidates(question)))


def matching_keys(source: str, keys: frozenset[str]) -> frozenset[str]:
    return frozenset(map(_canonical, key_candidates(source))) & keys
