from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.customers.models import Customer, CustomerProject, ProjectActionItem, ProjectApplicationProfile, ProjectNote


class CustomerProjectExportFormat(str, Enum):
    DOCX = "docx"
    PDF = "pdf"
    ACTIONS_CSV = "csv"


@dataclass(frozen=True)
class CustomerProjectExportOptions:
    include_contact_details: bool = False
    include_full_conversation_transcripts: bool = False


@dataclass(frozen=True)
class ExportedSourceSummary:
    citation_reference: str = ""
    source_title: str = ""
    pages: str = ""
    section: str = ""
    excerpt: str = ""
    evidence_status: str = ""


@dataclass(frozen=True)
class ExportedConversationMessage:
    role: str
    content: str
    created_at: str


@dataclass(frozen=True)
class ExportedConversationSummary:
    conversation_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
    latest_user_preview: str
    latest_assistant_preview: str
    sources: tuple[ExportedSourceSummary, ...] = ()
    transcript: tuple[ExportedConversationMessage, ...] = ()
    unavailable_notice: str = ""


@dataclass(frozen=True)
class ExportedComparisonCell:
    criterion: str
    product: str
    value: str
    evidence_status: str
    citations: tuple[str, ...] = ()
    excerpt: str = ""
    notes: str = ""


@dataclass(frozen=True)
class ExportedComparisonSummary:
    title: str
    products: tuple[str, ...]
    selected_criteria: tuple[str, ...]
    generated_at: str
    recommendation_summary: str
    recommendation_limitations: str
    missing_information: str
    structured_rows: tuple[ExportedComparisonCell, ...] = ()
    sources: tuple[ExportedSourceSummary, ...] = ()
    structured_complete: bool = False
    raw_answer_fallback_available: bool = False
    unavailable_notice: str = ""


@dataclass(frozen=True)
class ExportableCustomerProject:
    report_title: str
    generated_at: str
    customer: Customer
    project: CustomerProject
    application_profile: ProjectApplicationProfile | None
    deterministic_summary: str
    technical_risks: tuple[ProjectNote, ...]
    open_questions: tuple[ProjectNote, ...]
    customer_requirements: tuple[ProjectNote, ...]
    internal_notes: tuple[ProjectNote, ...]
    decisions: tuple[ProjectNote, ...]
    action_items: tuple[ProjectActionItem, ...]
    linked_conversations: tuple[ExportedConversationSummary, ...]
    linked_comparisons: tuple[ExportedComparisonSummary, ...]
    limitations: tuple[str, ...]
    missing_information: tuple[str, ...]
    source_count: int
    include_contact_details: bool
    include_full_conversation_transcripts: bool
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CustomerProjectExportFile:
    filename: str
    mime_type: str
    content: bytes
    format: CustomerProjectExportFormat
    generated_at: str
