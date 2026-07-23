from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RenderedTemplateSection:
    title: str
    content: str
    found: bool


def expected_sections_from_metadata(metadata: dict[str, object]) -> tuple[str, ...]:
    raw_sections = metadata.get("output_sections")
    if not isinstance(raw_sections, list):
        return ()
    return tuple(str(section) for section in raw_sections if str(section).strip())


def parse_template_sections(answer_text: str, expected_sections: tuple[str, ...]) -> tuple[RenderedTemplateSection, ...]:
    if not expected_sections:
        return ()
    found = _extract_heading_sections(answer_text, expected_sections)
    return tuple(
        RenderedTemplateSection(
            title=section,
            content=found.get(_normalize_heading(section), ""),
            found=_normalize_heading(section) in found,
        )
        for section in expected_sections
    )


def _extract_heading_sections(answer_text: str, expected_sections: tuple[str, ...]) -> dict[str, str]:
    expected = {_normalize_heading(section): section for section in expected_sections}
    matches: list[tuple[int, int, str]] = []
    for match in re.finditer(r"(?m)^\s{0,3}(?:#{1,4}\s*)?([A-Za-z][A-Za-z0-9 \-/&]+|[\u4e00-\u9fffA-Za-z0-9 \-/&]+)\s*[:：]?\s*$", answer_text):
        normalized = _normalize_heading(match.group(1))
        if normalized in expected:
            matches.append((match.start(), match.end(), normalized))
    output: dict[str, str] = {}
    for index, (_, heading_end, normalized) in enumerate(matches):
        next_start = matches[index + 1][0] if index + 1 < len(matches) else len(answer_text)
        content = answer_text[heading_end:next_start].strip()
        if content:
            output[normalized] = content
    return output


def _normalize_heading(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().casefold())
