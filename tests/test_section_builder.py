from __future__ import annotations

from src.structure.models import SectionCandidate, SectionSourceType, normalize_title, stable_section_id
from src.structure.section_builder import build_section_tree, evaluate_candidates, prefer_toc_and_heading_candidates


def candidate(title: str, level: int, page: int) -> SectionCandidate:
    return SectionCandidate(title, level, page, SectionSourceType.HEADING, 0.9)


def test_section_page_ranges_are_correct() -> None:
    sections = build_section_tree("doc", (candidate("手册 1", 1, 1), candidate("1.1 技巧", 2, 3), candidate("手册 2", 1, 8)), 10)

    assert sections[0].start_page == 1
    assert sections[0].end_page == 7
    assert sections[1].end_page == 7


def test_final_section_ends_at_document_last_page() -> None:
    sections = build_section_tree("doc", (candidate("Chapter 1", 1, 2), candidate("Chapter 2", 1, 5)), 9)

    assert sections[-1].end_page == 9


def test_duplicate_titles_on_different_pages_remain_distinct() -> None:
    sections = build_section_tree("doc", (candidate("案例分析", 2, 2), candidate("案例分析", 2, 7)), 10)

    assert len(sections) == 2
    assert sections[0].id != sections[1].id


def test_stable_section_ids() -> None:
    first = stable_section_id("doc", 1, "手册 1、沟通聊天", 3)
    second = stable_section_id("doc", 1, "手册 1、沟通聊天", 3)

    assert first == second


def test_confidence_threshold_rejects_weak_inferred_heading() -> None:
    weak = SectionCandidate("10个方法、5个步骤、100个战略，用起来了吗？", 1, 2, SectionSourceType.INFERRED, 0.58)

    accepted, diagnostics = evaluate_candidates((weak,), minimum_confidence=0.68)

    assert accepted == ()
    assert diagnostics[0].accepted is False
    assert diagnostics[0].reason == "below minimum confidence"


def test_toc_body_duplicate_merges_to_one_candidate() -> None:
    toc = SectionCandidate("提升客户信任的沟通技巧", 2, 10, SectionSourceType.TOC, 0.88)
    body = SectionCandidate("提升客户信任的沟通技巧", 2, 12, SectionSourceType.HEADING, 0.9)

    merged = prefer_toc_and_heading_candidates((toc,), (body,))

    assert len(merged) == 1
    assert merged[0].title == toc.title
    assert merged[0].page_number == 12
    assert merged[0].confidence == 0.9


def test_reliable_toc_suppresses_unmatched_body_candidate() -> None:
    toc_title = normalize_title("手册1、沟通聊天")
    toc = SectionCandidate("手册1、沟通聊天", 1, 3, SectionSourceType.TOC, 0.9)
    body_list = SectionCandidate("1、行业上下游交换项目（很多）", 2, 4, SectionSourceType.HEADING, 0.7)

    accepted, diagnostics = evaluate_candidates((toc, body_list), reliable_toc_titles={toc_title})

    assert [candidate.title for candidate in accepted] == ["手册1、沟通聊天"]
    assert any(diagnostic.title == body_list.title and not diagnostic.accepted for diagnostic in diagnostics)
