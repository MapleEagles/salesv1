from __future__ import annotations

from dataclasses import replace

from src.structure.models import (
    CandidateDiagnostic,
    DocumentSection,
    SectionCandidate,
    SectionSourceType,
    normalize_title,
    stable_section_id,
)


def build_section_tree(
    document_id: str,
    candidates: tuple[SectionCandidate, ...],
    document_last_page: int,
    minimum_confidence: float = 0.68,
    reliable_toc_titles: set[str] | None = None,
) -> tuple[DocumentSection, ...]:
    unique_candidates, _ = evaluate_candidates(candidates, minimum_confidence, reliable_toc_titles)
    ordered_candidates = sorted(unique_candidates, key=lambda item: (item.page_number, item.level, item.order_hint, normalize_title(item.title)))
    sections: list[DocumentSection] = []
    parent_stack: dict[int, str] = {}

    for order_index, candidate in enumerate(ordered_candidates):
        level = min(max(candidate.level, 1), 3)
        parent_id = None
        if level > 1:
            for parent_level in range(level - 1, 0, -1):
                if parent_level in parent_stack:
                    parent_id = parent_stack[parent_level]
                    break

        section = DocumentSection(
            id=stable_section_id(document_id, level, candidate.title, candidate.page_number),
            document_id=document_id,
            parent_section_id=parent_id,
            title=candidate.title,
            normalized_title=normalize_title(candidate.title),
            level=level,
            order_index=order_index,
            start_page=max(1, min(candidate.page_number, document_last_page)),
            end_page=document_last_page,
            source_type=candidate.source_type,
            confidence=candidate.confidence,
            is_manual=False,
        )
        sections.append(section)
        parent_stack[level] = section.id
        for child_level in range(level + 1, 5):
            parent_stack.pop(child_level, None)

    return assign_page_ranges(tuple(sections), document_last_page)


def evaluate_candidates(
    candidates: tuple[SectionCandidate, ...],
    minimum_confidence: float = 0.68,
    reliable_toc_titles: set[str] | None = None,
) -> tuple[tuple[SectionCandidate, ...], tuple[CandidateDiagnostic, ...]]:
    reliable_toc_titles = reliable_toc_titles or set()
    reliable_toc_available = bool(reliable_toc_titles)
    accepted: list[SectionCandidate] = []
    diagnostics: list[CandidateDiagnostic] = []

    for candidate in deduplicate_candidates(candidates):
        normalized = normalize_title(candidate.title)
        is_toc_or_match = candidate.source_type == SectionSourceType.TOC or normalized in reliable_toc_titles
        is_strong_level_one = candidate.level == 1 and candidate.confidence >= 0.84
        reason = "accepted"

        if candidate.confidence < minimum_confidence:
            reason = "below minimum confidence"
        elif reliable_toc_available and not (is_toc_or_match or is_strong_level_one):
            reason = "reliable TOC available; weak body candidate suppressed"
        elif candidate.level == 1 and not (candidate.source_type == SectionSourceType.TOC or is_strong_level_one):
            reason = "level 1 requires a strong structural pattern"

        accepted_flag = reason == "accepted"
        diagnostics.append(
            CandidateDiagnostic(
                title=candidate.title,
                page_number=candidate.page_number,
                proposed_level=candidate.level,
                source_type=candidate.source_type,
                confidence=candidate.confidence,
                accepted=accepted_flag,
                reason=reason,
            )
        )
        if accepted_flag:
            accepted.append(candidate)

    return tuple(accepted), tuple(diagnostics)


def deduplicate_candidates(candidates: tuple[SectionCandidate, ...]) -> tuple[SectionCandidate, ...]:
    by_key: dict[tuple[int, int, str], SectionCandidate] = {}
    for candidate in candidates:
        key = (candidate.page_number, candidate.level, normalize_title(candidate.title))
        existing = by_key.get(key)
        if existing is None or candidate.confidence > existing.confidence:
            by_key[key] = candidate
    return tuple(by_key.values())


def assign_page_ranges(sections: tuple[DocumentSection, ...], document_last_page: int) -> tuple[DocumentSection, ...]:
    updated: list[DocumentSection] = []
    for index, section in enumerate(sections):
        end_page = document_last_page
        for next_section in sections[index + 1 :]:
            if next_section.level <= section.level:
                end_page = max(section.start_page, next_section.start_page - 1)
                break
        updated.append(replace(section, end_page=end_page))
    return tuple(updated)


def prefer_toc_and_heading_candidates(
    toc_candidates: tuple[SectionCandidate, ...],
    heading_candidates: tuple[SectionCandidate, ...],
) -> tuple[SectionCandidate, ...]:
    if not toc_candidates:
        return heading_candidates

    title_to_heading: dict[str, SectionCandidate] = {}
    for candidate in heading_candidates:
        normalized = normalize_title(candidate.title)
        if normalized not in title_to_heading or candidate.confidence > title_to_heading[normalized].confidence:
            title_to_heading[normalized] = candidate

    merged: list[SectionCandidate] = []
    for candidate in toc_candidates:
        normalized = normalize_title(candidate.title)
        heading = title_to_heading.get(normalized)
        page_number = heading.page_number if heading and heading.confidence >= 0.85 else candidate.page_number
        confidence = max(candidate.confidence, heading.confidence if heading else candidate.confidence)
        merged.append(replace(candidate, page_number=page_number, confidence=confidence))

    toc_titles = {normalize_title(candidate.title) for candidate in toc_candidates}
    merged.extend(candidate for candidate in heading_candidates if normalize_title(candidate.title) not in toc_titles)
    return tuple(merged)
