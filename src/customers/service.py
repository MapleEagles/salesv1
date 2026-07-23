from __future__ import annotations

from dataclasses import replace
from datetime import date

from src.chat.models import ChatConversation, ChatWorkspaceMessage
from src.chat.service import ChatService
from src.customers.models import (
    ACTION_STATUS_LABELS,
    NOTE_TYPE_LABELS,
    PROJECT_STATUS_LABELS,
    ActionItemStatus,
    Customer,
    CustomerProject,
    ProjectActionItem,
    ProjectApplicationProfile,
    ProjectChatStart,
    ProjectComparisonLink,
    ProjectComparisonPrefill,
    ProjectConversationLink,
    ProjectNote,
    ProjectNoteType,
    ProjectStatus,
    ProjectSummary,
)
from src.customers.repository import CustomerRepository, CustomerRepositoryError


MAX_SHORT_TEXT_LENGTH = 160
MAX_LONG_TEXT_LENGTH = 5000
MISSING_PROFILE_FIELDS = {
    "substrate_a": "Substrate/material A",
    "substrate_b": "Substrate/material B",
    "application_method": "Application method",
    "cure_constraints": "Cure constraints",
    "service_temperature": "Service-temperature range",
    "environmental_exposure": "Environmental exposure",
}


class CustomerProjectServiceError(RuntimeError):
    pass


class CustomerProjectValidationError(ValueError):
    pass


class CustomerProjectService:
    def __init__(self, repository: CustomerRepository, chat_service: ChatService | None = None) -> None:
        self.repository = repository
        self.chat_service = chat_service

    def initialize(self) -> None:
        self.repository.initialize()

    def create_customer(
        self,
        name: str,
        company_name: str = "",
        contact_name: str = "",
        email: str = "",
        phone: str = "",
        notes: str = "",
    ) -> Customer:
        return self.repository.create_customer(
            name=required_text(name, "Customer or company name"),
            company_name=optional_text(company_name),
            contact_name=optional_text(contact_name),
            email=optional_text(email),
            phone=optional_text(phone),
            notes=optional_text(notes, MAX_LONG_TEXT_LENGTH),
        )

    def list_customers(self) -> list[Customer]:
        return self.repository.list_customers()

    def update_customer(
        self,
        customer_id: str,
        name: str,
        company_name: str = "",
        contact_name: str = "",
        email: str = "",
        phone: str = "",
        notes: str = "",
    ) -> Customer:
        return self.repository.update_customer(
            customer_id,
            required_text(name, "Customer or company name"),
            optional_text(company_name),
            optional_text(contact_name),
            optional_text(email),
            optional_text(phone),
            optional_text(notes, MAX_LONG_TEXT_LENGTH),
        )

    def delete_customer(self, customer_id: str) -> None:
        self.repository.delete_customer(customer_id)

    def create_project(
        self,
        customer_id: str,
        title: str,
        status: ProjectStatus | str = ProjectStatus.NEW,
        description: str = "",
        application: str = "",
    ) -> CustomerProject:
        if self.repository.get_customer(customer_id) is None:
            raise CustomerProjectValidationError("Selected customer was not found.")
        return self.repository.create_project(
            customer_id=customer_id,
            title=required_text(title, "Project title"),
            status=project_status(status),
            description=optional_text(description, MAX_LONG_TEXT_LENGTH),
            application=optional_text(application, MAX_LONG_TEXT_LENGTH),
        )

    def list_projects(self, customer_id: str | None = None) -> list[CustomerProject]:
        return self.repository.list_projects(customer_id)

    def update_project(
        self,
        project_id: str,
        title: str,
        status: ProjectStatus | str,
        description: str = "",
        application: str = "",
    ) -> CustomerProject:
        return self.repository.update_project(
            project_id,
            required_text(title, "Project title"),
            project_status(status),
            optional_text(description, MAX_LONG_TEXT_LENGTH),
            optional_text(application, MAX_LONG_TEXT_LENGTH),
        )

    def delete_project(self, project_id: str) -> None:
        self.repository.delete_project(project_id)

    def save_profile(self, profile: ProjectApplicationProfile) -> ProjectApplicationProfile:
        if self.repository.get_project(profile.project_id) is None:
            raise CustomerProjectValidationError("Selected project was not found.")
        normalized = replace(
            profile,
            substrate_a=optional_text(profile.substrate_a),
            substrate_b=optional_text(profile.substrate_b),
            surface_condition=optional_text(profile.surface_condition),
            application_method=optional_text(profile.application_method),
            bond_gap=optional_text(profile.bond_gap),
            cure_constraints=optional_text(profile.cure_constraints, MAX_LONG_TEXT_LENGTH),
            fixture_time_requirement=optional_text(profile.fixture_time_requirement),
            service_temperature=optional_text(profile.service_temperature),
            environmental_exposure=optional_text(profile.environmental_exposure, MAX_LONG_TEXT_LENGTH),
            flexibility_requirement=optional_text(profile.flexibility_requirement),
            production_speed=optional_text(profile.production_speed),
            production_constraints=optional_text(profile.production_constraints, MAX_LONG_TEXT_LENGTH),
            regulatory_requirements=optional_text(profile.regulatory_requirements, MAX_LONG_TEXT_LENGTH),
            annual_volume=optional_text(profile.annual_volume),
            additional_context=optional_text(profile.additional_context, MAX_LONG_TEXT_LENGTH),
        )
        return self.repository.save_profile(normalized)

    def get_profile(self, project_id: str) -> ProjectApplicationProfile | None:
        return self.repository.get_profile(project_id)

    def link_conversation(self, project_id: str, conversation_id: str) -> None:
        if self.repository.get_project(project_id) is None:
            raise CustomerProjectValidationError("Selected project was not found.")
        self.repository.link_conversation(project_id, required_text(conversation_id, "Conversation"))

    def unlink_conversation(self, project_id: str, conversation_id: str) -> None:
        self.repository.unlink_conversation(project_id, conversation_id)

    def list_conversation_links(self, project_id: str) -> list[ProjectConversationLink]:
        return self.repository.list_conversation_links(project_id)

    def link_comparison(
        self,
        project_id: str,
        title: str,
        conversation_id: str | None = None,
        message_id: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        if self.repository.get_project(project_id) is None:
            raise CustomerProjectValidationError("Selected project was not found.")
        self.repository.link_comparison(
            project_id=project_id,
            title=required_text(title, "Comparison title"),
            conversation_id=optional_text(conversation_id or "") or None,
            message_id=optional_text(message_id or "") or None,
            metadata=metadata or {},
        )

    def unlink_comparison(self, project_id: str, title: str, created_at: str) -> None:
        self.repository.unlink_comparison(project_id, title, created_at)

    def list_comparison_links(self, project_id: str) -> list[ProjectComparisonLink]:
        return self.repository.list_comparison_links(project_id)

    def create_note(self, project_id: str, note_type: ProjectNoteType | str, content: str) -> ProjectNote:
        return self.repository.create_note(project_id, note_type_value(note_type), required_text(content, "Note content", MAX_LONG_TEXT_LENGTH))

    def update_note(self, note_id: str, note_type: ProjectNoteType | str, content: str) -> ProjectNote:
        return self.repository.update_note(note_id, note_type_value(note_type), required_text(content, "Note content", MAX_LONG_TEXT_LENGTH))

    def delete_note(self, note_id: str) -> None:
        self.repository.delete_note(note_id)

    def create_action_item(
        self,
        project_id: str,
        description: str,
        status: ActionItemStatus | str = ActionItemStatus.OPEN,
        due_date: str = "",
    ) -> ProjectActionItem:
        return self.repository.create_action_item(
            project_id,
            required_text(description, "Action item description", MAX_LONG_TEXT_LENGTH),
            action_status(status),
            due_date_value(due_date),
        )

    def update_action_item(
        self,
        action_id: str,
        description: str,
        status: ActionItemStatus | str,
        due_date: str = "",
    ) -> ProjectActionItem:
        return self.repository.update_action_item(
            action_id,
            required_text(description, "Action item description", MAX_LONG_TEXT_LENGTH),
            action_status(status),
            due_date_value(due_date),
        )

    def delete_action_item(self, action_id: str) -> None:
        self.repository.delete_action_item(action_id)

    def assemble_summary(self, project_id: str) -> ProjectSummary:
        project = self.repository.get_project(project_id)
        if project is None:
            raise CustomerProjectServiceError("Project was not found.")
        customer = self.repository.get_customer(project.customer_id)
        if customer is None:
            raise CustomerProjectServiceError("Project customer was not found.")
        profile = self.repository.get_profile(project_id)
        return ProjectSummary(
            customer=customer,
            project=project,
            profile=profile,
            conversations=tuple(self.repository.list_conversation_links(project_id)),
            comparisons=tuple(self.repository.list_comparison_links(project_id)),
            notes=tuple(self.repository.list_notes(project_id)),
            action_items=tuple(self.repository.list_action_items(project_id)),
            missing_critical_information=missing_critical_profile_fields(profile),
        )

    def start_project_chat(self, project_id: str) -> ProjectChatStart:
        if self.chat_service is None:
            raise CustomerProjectServiceError("Chat service is not configured.")
        summary = self.assemble_summary(project_id)
        conversation = self.chat_service.create_new_conversation()
        title = f"Project: {summary.project.title}"
        self.chat_service.rename_conversation(conversation.id, title)
        self.repository.link_conversation(project_id, conversation.id)
        return ProjectChatStart(
            conversation_id=conversation.id,
            title=title,
            visible_context=project_visible_chat_context(summary),
        )

    def comparison_prefill(self, project_id: str) -> ProjectComparisonPrefill:
        summary = self.assemble_summary(project_id)
        profile = summary.profile or ProjectApplicationProfile(project_id=project_id)
        substrates = " / ".join(part for part in (profile.substrate_a, profile.substrate_b) if part)
        priorities = "; ".join(
            part
            for part in (
                profile.fixture_time_requirement,
                profile.flexibility_requirement,
                profile.regulatory_requirements,
                profile.annual_volume,
            )
            if part
        )
        return ProjectComparisonPrefill(
            application_context=summary.project.application or summary.project.description,
            substrates_materials=substrates,
            service_temperature=profile.service_temperature,
            cure_constraints=profile.cure_constraints,
            process_constraints=profile.production_constraints or profile.production_speed,
            environmental_exposure=profile.environmental_exposure,
            customer_priorities=priorities,
            additional_notes=profile.additional_context,
        )


def project_status(value: ProjectStatus | str) -> ProjectStatus:
    if isinstance(value, ProjectStatus):
        return value
    try:
        return ProjectStatus(value)
    except ValueError as exc:
        raise CustomerProjectValidationError("Project status is not valid.") from exc


def note_type_value(value: ProjectNoteType | str) -> ProjectNoteType:
    if isinstance(value, ProjectNoteType):
        return value
    try:
        return ProjectNoteType(value)
    except ValueError as exc:
        raise CustomerProjectValidationError("Project note type is not valid.") from exc


def action_status(value: ActionItemStatus | str) -> ActionItemStatus:
    if isinstance(value, ActionItemStatus):
        return value
    try:
        return ActionItemStatus(value)
    except ValueError as exc:
        raise CustomerProjectValidationError("Action item status is not valid.") from exc


def required_text(value: str, field_name: str, limit: int = MAX_SHORT_TEXT_LENGTH) -> str:
    cleaned = optional_text(value, limit)
    if not cleaned:
        raise CustomerProjectValidationError(f"{field_name} must not be blank.")
    return cleaned


def optional_text(value: str, limit: int = MAX_SHORT_TEXT_LENGTH) -> str:
    cleaned = " ".join(str(value or "").strip().split())
    if len(cleaned) > limit:
        raise CustomerProjectValidationError(f"Text is too long. Limit: {limit} characters.")
    return cleaned


def due_date_value(value: str) -> str:
    cleaned = optional_text(value)
    if not cleaned:
        return ""
    try:
        date.fromisoformat(cleaned)
    except ValueError as exc:
        raise CustomerProjectValidationError("Due date must use YYYY-MM-DD format.") from exc
    return cleaned


def missing_critical_profile_fields(profile: ProjectApplicationProfile | None) -> tuple[str, ...]:
    if profile is None:
        return tuple(MISSING_PROFILE_FIELDS.values())
    missing = [
        label
        for field_name, label in MISSING_PROFILE_FIELDS.items()
        if not getattr(profile, field_name).strip()
    ]
    return tuple(missing)


def project_visible_chat_context(summary: ProjectSummary) -> str:
    profile = summary.profile or ProjectApplicationProfile(project_id=summary.project.id)
    lines = [
        "Visible project context for this chat:",
        f"Customer: {summary.customer.name}",
        f"Project: {summary.project.title}",
        f"Status: {PROJECT_STATUS_LABELS[summary.project.status]}",
        f"Application: {summary.project.application or 'Not provided'}",
        f"Substrates: {profile.substrate_a or 'Not provided'} / {profile.substrate_b or 'Not provided'}",
        f"Cure constraints: {profile.cure_constraints or 'Not provided'}",
        f"Service temperature: {profile.service_temperature or 'Not provided'}",
        f"Environmental exposure: {profile.environmental_exposure or 'Not provided'}",
    ]
    if summary.missing_critical_information:
        lines.append(f"Missing critical information: {', '.join(summary.missing_critical_information)}")
    return "\n".join(lines)


def comparison_metadata_from_message(message: ChatWorkspaceMessage) -> dict[str, object] | None:
    if message.answer and isinstance(message.answer.template_metadata.get("comparison"), dict):
        return message.answer.template_metadata["comparison"]
    template_metadata = message.metadata.get("template")
    if isinstance(template_metadata, dict) and isinstance(template_metadata.get("comparison"), dict):
        return template_metadata["comparison"]
    return None


def comparison_title_from_metadata(metadata: dict[str, object], fallback: str) -> str:
    products = metadata.get("products")
    if isinstance(products, list) and products:
        return f"Comparison: {', '.join(str(product) for product in products if product)}"
    return fallback


def note_type_labels() -> dict[str, ProjectNoteType]:
    return {label: value for value, label in NOTE_TYPE_LABELS.items()}


def project_status_labels() -> dict[str, ProjectStatus]:
    return {label: value for value, label in PROJECT_STATUS_LABELS.items()}


def action_status_labels() -> dict[str, ActionItemStatus]:
    return {label: value for value, label in ACTION_STATUS_LABELS.items()}
