from __future__ import annotations

from src.retrieval.title_scoring import chinese_bigrams, text_features, title_similarity


def test_title_score_is_bounded() -> None:
    score = title_similarity("销售项目报价策略", "报价谈判技巧")

    assert 0.0 <= score <= 1.0


def test_identical_normalized_title_and_query_produce_high_score() -> None:
    assert title_similarity("  Sales   Pricing Strategy ", "sales pricing strategy") == 1.0


def test_unrelated_title_produces_low_score() -> None:
    assert title_similarity("销售项目报价策略", "胶粘剂固化温度") == 0.0


def test_chinese_punctuation_normalization() -> None:
    assert title_similarity("报价，谈判：策略", "报价谈判策略") > 0.5


def test_chinese_bigram_generation() -> None:
    assert chinese_bigrams("报价策略") == ["报价", "价策", "策略"]


def test_english_case_normalization() -> None:
    assert text_features("ASTM D1002 Pricing") == text_features("astm d1002 pricing")
