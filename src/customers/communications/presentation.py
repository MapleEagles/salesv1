from __future__ import annotations

from src.customers.communications.models import (
    GENERATION_MODE_LABELS,
    LANGUAGE_LABELS,
    STATUS_LABELS,
    TONE_LABELS,
    CommunicationDraft,
    draft_type_catalog,
)


def draft_rows(drafts: list[CommunicationDraft]) -> list[dict[str, object]]:
    labels = {draft_type.id: draft_type.display_name for draft_type in draft_type_catalog()}
    return [
        {
            "Title": draft.title,
            "Type": labels.get(draft.draft_type, draft.draft_type),
            "Language": LANGUAGE_LABELS[draft.language],
            "Tone": TONE_LABELS[draft.tone],
            "Status": STATUS_LABELS[draft.status],
            "Generation": GENERATION_MODE_LABELS[draft.generation_mode],
            "Created": draft.created_at[:19],
            "Updated": draft.updated_at[:19],
        }
        for draft in drafts
    ]
