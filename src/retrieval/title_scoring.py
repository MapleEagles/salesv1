from __future__ import annotations

import unicodedata


def title_similarity(query_text: str, section_title: str) -> float:
    query_features = text_features(query_text)
    title_features = text_features(section_title)
    if not query_features or not title_features:
        return 0.0
    overlap = len(query_features & title_features)
    return (2.0 * overlap) / (len(query_features) + len(title_features))


def text_features(text: str) -> set[str]:
    cjk_runs, alnum_tokens = _token_runs(text)
    features = {f"en:{token}" for token in alnum_tokens}
    for run in cjk_runs:
        for bigram in chinese_bigrams(run):
            features.add(f"zh:{bigram}")
    return features


def chinese_bigrams(text: str) -> list[str]:
    chars = [char for char in text if _is_cjk(char)]
    if not chars:
        return []
    if len(chars) == 1:
        return chars
    return ["".join(chars[index : index + 2]) for index in range(len(chars) - 1)]


def _token_runs(text: str) -> tuple[list[str], list[str]]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    cjk_runs: list[str] = []
    alnum_tokens: list[str] = []
    current_cjk: list[str] = []
    current_alnum: list[str] = []

    def flush_cjk() -> None:
        if current_cjk:
            cjk_runs.append("".join(current_cjk))
            current_cjk.clear()

    def flush_alnum() -> None:
        if current_alnum:
            alnum_tokens.append("".join(current_alnum))
            current_alnum.clear()

    for char in normalized:
        if _is_cjk(char):
            flush_alnum()
            current_cjk.append(char)
        elif char.isalnum() and char.isascii():
            flush_cjk()
            current_alnum.append(char)
        else:
            flush_cjk()
            flush_alnum()
    flush_cjk()
    flush_alnum()
    return cjk_runs, alnum_tokens


def _is_cjk(char: str) -> bool:
    codepoint = ord(char)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x2A6DF
        or 0x2A700 <= codepoint <= 0x2B73F
        or 0x2B740 <= codepoint <= 0x2B81F
        or 0x2B820 <= codepoint <= 0x2CEAF
    )
