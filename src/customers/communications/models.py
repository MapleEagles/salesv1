from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class CommunicationDraftStatus(str, Enum):
    DRAFT = "draft"
    REVIEWED = "reviewed"
    APPROVED = "approved"
    ARCHIVED = "archived"


class CommunicationGenerationMode(str, Enum):
    GENERATED = "generated"
    MANUAL = "manual"
    EDITED_GENERATED = "edited_generated"


class CommunicationLanguage(str, Enum):
    ENGLISH = "english"
    SIMPLIFIED_CHINESE = "simplified_chinese"
    BILINGUAL = "bilingual"


class CommunicationTone(str, Enum):
    CONCISE = "concise"
    PROFESSIONAL = "professional"
    CONSULTATIVE = "consultative"
    TECHNICAL = "technical"
    FRIENDLY_PROFESSIONAL = "friendly_professional"
    FORMAL = "formal"


STATUS_LABELS: dict[CommunicationDraftStatus, str] = {
    CommunicationDraftStatus.DRAFT: "Draft",
    CommunicationDraftStatus.REVIEWED: "Reviewed",
    CommunicationDraftStatus.APPROVED: "Approved",
    CommunicationDraftStatus.ARCHIVED: "Archived",
}

GENERATION_MODE_LABELS: dict[CommunicationGenerationMode, str] = {
    CommunicationGenerationMode.GENERATED: "Generated",
    CommunicationGenerationMode.MANUAL: "Manual",
    CommunicationGenerationMode.EDITED_GENERATED: "Edited Generated",
}

LANGUAGE_LABELS: dict[CommunicationLanguage, str] = {
    CommunicationLanguage.ENGLISH: "English",
    CommunicationLanguage.SIMPLIFIED_CHINESE: "Simplified Chinese",
    CommunicationLanguage.BILINGUAL: "Bilingual English + Simplified Chinese",
}

TONE_LABELS: dict[CommunicationTone, str] = {
    CommunicationTone.CONCISE: "Concise",
    CommunicationTone.PROFESSIONAL: "Professional",
    CommunicationTone.CONSULTATIVE: "Consultative",
    CommunicationTone.TECHNICAL: "Technical",
    CommunicationTone.FRIENDLY_PROFESSIONAL: "Friendly Professional",
    CommunicationTone.FORMAL: "Formal",
}


@dataclass(frozen=True)
class CommunicationDraftType:
    id: str
    display_name: str
    description: str
    expected_output_sections: tuple[str, ...]
    default_tone: CommunicationTone
    product_evidence_required: bool


@dataclass(frozen=True)
class CommunicationContextOptions:
    include_customer_name: bool = True
    include_company: bool = True
    include_application_profile: bool = True
    include_customer_requirements: bool = True
    include_technical_risks: bool = False
    include_open_questions: bool = True
    include_decisions: bool = True
    include_action_items: bool = True
    include_internal_notes: bool = False
    selected_conversation_ids: tuple[str, ...] = ()
    selected_comparison_keys: tuple[str, ...] = ()
    additional_user_notes: str = ""


@dataclass(frozen=True)
class CommunicationContextPreview:
    project_id: str
    visible_context: str
    included_sections: tuple[str, ...]
    excluded_sections: tuple[str, ...]
    selected_conversation_ids: tuple[str, ...]
    selected_comparison_keys: tuple[str, ...]


@dataclass(frozen=True)
class CommunicationSource:
    citation_marker: str
    source_title: str
    pages: str
    section: str
    excerpt: str
    evidence_status: str = ""
    linked_conversation_id: str = ""
    linked_comparison_title: str = ""


@dataclass(frozen=True)
class CommunicationDraft:
    id: str
    project_id: str
    draft_type: str
    title: str
    subject: str
    body: str
    language: CommunicationLanguage
    tone: CommunicationTone
    status: CommunicationDraftStatus
    generation_mode: CommunicationGenerationMode
    source_metadata: dict[str, object]
    context_metadata: dict[str, object]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class CommunicationDraftGenerationRequest:
    project_id: str
    draft_type: str
    language: CommunicationLanguage
    tone: CommunicationTone
    context_options: CommunicationContextOptions
    model: str | None = None


@dataclass(frozen=True)
class CommunicationDraftExportFile:
    filename: str
    mime_type: str
    content: bytes
    generated_at: str


DRAFT_TYPES: tuple[CommunicationDraftType, ...] = (
    CommunicationDraftType("technical_response", "Technical Response", "Answer a customer technical question with grounded caveats.", ("Subject", "Greeting", "Main Message", "Technical Details", "Limitations or Caveats", "Requested Next Steps", "Closing", "Internal Evidence Notes"), CommunicationTone.TECHNICAL, True),
    CommunicationDraftType("request_for_information", "Request for Additional Information", "Ask the customer for missing application details.", ("Subject", "Greeting", "Main Message", "Requested Next Steps", "Closing"), CommunicationTone.PROFESSIONAL, False),
    CommunicationDraftType("sample_follow_up", "Sample Follow-up", "Follow up after sample shipment or evaluation.", ("Subject", "Greeting", "Main Message", "Requested Next Steps", "Closing"), CommunicationTone.FRIENDLY_PROFESSIONAL, False),
    CommunicationDraftType("trial_follow_up", "Trial Follow-up", "Follow up after a production or lab trial.", ("Subject", "Greeting", "Main Message", "Technical Details", "Requested Next Steps", "Closing"), CommunicationTone.CONSULTATIVE, True),
    CommunicationDraftType("meeting_follow_up", "Meeting Follow-up", "Summarize a customer meeting and next steps.", ("Subject", "Greeting", "Main Message", "Requested Next Steps", "Closing"), CommunicationTone.PROFESSIONAL, False),
    CommunicationDraftType("risk_limitation_notice", "Risk and Limitation Notice", "Communicate technical risk or uncertainty carefully.", ("Subject", "Greeting", "Main Message", "Limitations or Caveats", "Requested Next Steps", "Closing"), CommunicationTone.FORMAL, True),
    CommunicationDraftType("product_recommendation_follow_up", "Product Recommendation Follow-up", "Follow up on a product recommendation with evidence constraints.", ("Subject", "Greeting", "Main Message", "Technical Details", "Limitations or Caveats", "Requested Next Steps", "Closing", "Internal Evidence Notes"), CommunicationTone.CONSULTATIVE, True),
    CommunicationDraftType("product_comparison_summary", "Product Comparison Summary", "Summarize a saved product comparison for the customer.", ("Subject", "Greeting", "Main Message", "Technical Details", "Limitations or Caveats", "Requested Next Steps", "Closing", "Internal Evidence Notes"), CommunicationTone.PROFESSIONAL, True),
    CommunicationDraftType("internal_review_draft", "Internal Review Draft", "Prepare an internal review note before customer communication.", ("Subject", "Main Message", "Technical Details", "Limitations or Caveats", "Requested Next Steps", "Internal Evidence Notes"), CommunicationTone.TECHNICAL, True),
    CommunicationDraftType("general_customer_email", "General Customer Email", "Draft a general customer-ready email.", ("Subject", "Greeting", "Main Message", "Requested Next Steps", "Closing"), CommunicationTone.PROFESSIONAL, False),
)


def draft_type_catalog() -> tuple[CommunicationDraftType, ...]:
    return DRAFT_TYPES


def get_draft_type(draft_type_id: str) -> CommunicationDraftType:
    for draft_type in DRAFT_TYPES:
        if draft_type.id == draft_type_id:
            return draft_type
    raise ValueError("Unknown communication draft type.")


def language_options() -> tuple[CommunicationLanguage, ...]:
    return tuple(CommunicationLanguage)


def tone_options() -> tuple[CommunicationTone, ...]:
    return tuple(CommunicationTone)
