from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ProjectStatus(str, Enum):
    NEW = "new"
    DISCOVERY = "discovery"
    TECHNICAL_REVIEW = "technical_review"
    SAMPLING = "sampling"
    TRIAL = "trial"
    QUOTATION = "quotation"
    WON = "won"
    LOST = "lost"
    ON_HOLD = "on_hold"


class ProjectNoteType(str, Enum):
    TECHNICAL_RISK = "technical_risk"
    OPEN_QUESTION = "open_question"
    CUSTOMER_REQUIREMENT = "customer_requirement"
    INTERNAL_NOTE = "internal_note"
    DECISION = "decision"


class ActionItemStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    DONE = "done"


PROJECT_STATUS_LABELS: dict[ProjectStatus, str] = {
    ProjectStatus.NEW: "New",
    ProjectStatus.DISCOVERY: "Discovery",
    ProjectStatus.TECHNICAL_REVIEW: "Technical Review",
    ProjectStatus.SAMPLING: "Sampling",
    ProjectStatus.TRIAL: "Trial",
    ProjectStatus.QUOTATION: "Quotation",
    ProjectStatus.WON: "Won",
    ProjectStatus.LOST: "Lost",
    ProjectStatus.ON_HOLD: "On Hold",
}

NOTE_TYPE_LABELS: dict[ProjectNoteType, str] = {
    ProjectNoteType.TECHNICAL_RISK: "Technical Risk",
    ProjectNoteType.OPEN_QUESTION: "Open Question",
    ProjectNoteType.CUSTOMER_REQUIREMENT: "Customer Requirement",
    ProjectNoteType.INTERNAL_NOTE: "Internal Note",
    ProjectNoteType.DECISION: "Decision",
}

ACTION_STATUS_LABELS: dict[ActionItemStatus, str] = {
    ActionItemStatus.OPEN: "Open",
    ActionItemStatus.IN_PROGRESS: "In Progress",
    ActionItemStatus.BLOCKED: "Blocked",
    ActionItemStatus.DONE: "Done",
}


@dataclass(frozen=True)
class Customer:
    id: str
    name: str
    company_name: str
    contact_name: str
    email: str
    phone: str
    notes: str
    created_at: str
    updated_at: str
    project_count: int = 0


@dataclass(frozen=True)
class CustomerProject:
    id: str
    customer_id: str
    title: str
    status: ProjectStatus
    description: str
    application: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ProjectApplicationProfile:
    project_id: str
    substrate_a: str = ""
    substrate_b: str = ""
    surface_condition: str = ""
    application_method: str = ""
    bond_gap: str = ""
    cure_constraints: str = ""
    fixture_time_requirement: str = ""
    service_temperature: str = ""
    environmental_exposure: str = ""
    flexibility_requirement: str = ""
    production_speed: str = ""
    production_constraints: str = ""
    regulatory_requirements: str = ""
    annual_volume: str = ""
    additional_context: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class ProjectConversationLink:
    project_id: str
    conversation_id: str
    created_at: str
    title: str | None = None
    updated_at: str | None = None
    missing_reference: bool = False


@dataclass(frozen=True)
class ProjectComparisonLink:
    project_id: str
    title: str
    created_at: str
    conversation_id: str | None = None
    message_id: str | None = None
    metadata: dict[str, object] | None = None
    malformed_metadata: bool = False


@dataclass(frozen=True)
class ProjectNote:
    id: str
    project_id: str
    note_type: ProjectNoteType
    content: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ProjectActionItem:
    id: str
    project_id: str
    description: str
    status: ActionItemStatus
    due_date: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ProjectSummary:
    customer: Customer
    project: CustomerProject
    profile: ProjectApplicationProfile | None
    conversations: tuple[ProjectConversationLink, ...]
    comparisons: tuple[ProjectComparisonLink, ...]
    notes: tuple[ProjectNote, ...]
    action_items: tuple[ProjectActionItem, ...]
    missing_critical_information: tuple[str, ...]


@dataclass(frozen=True)
class ProjectChatStart:
    conversation_id: str
    title: str
    visible_context: str


@dataclass(frozen=True)
class ProjectComparisonPrefill:
    application_context: str
    substrates_materials: str
    service_temperature: str
    cure_constraints: str
    process_constraints: str
    environmental_exposure: str
    customer_priorities: str
    additional_notes: str
