from __future__ import annotations

from datetime import date

from src.customers.models import (
    ACTION_STATUS_LABELS,
    NOTE_TYPE_LABELS,
    PROJECT_STATUS_LABELS,
    ActionItemStatus,
    Customer,
    CustomerProject,
    ProjectActionItem,
    ProjectApplicationProfile,
    ProjectComparisonLink,
    ProjectConversationLink,
    ProjectNote,
    ProjectSummary,
)


def customer_rows(customers: list[Customer]) -> list[dict[str, object]]:
    return [
        {
            "Customer": customer.name,
            "Company": customer.company_name,
            "Contact": customer.contact_name,
            "Projects": customer.project_count,
            "Updated": customer.updated_at[:19],
        }
        for customer in customers
    ]


def project_rows(projects: list[CustomerProject]) -> list[dict[str, object]]:
    return [
        {
            "Project": project.title,
            "Status": PROJECT_STATUS_LABELS[project.status],
            "Application": project.application,
            "Updated": project.updated_at[:19],
        }
        for project in projects
    ]


def note_rows(notes: tuple[ProjectNote, ...]) -> list[dict[str, object]]:
    return [
        {
            "Type": NOTE_TYPE_LABELS[note.note_type],
            "Content": note.content,
            "Created": note.created_at[:19],
        }
        for note in notes
    ]


def action_item_rows(action_items: tuple[ProjectActionItem, ...]) -> list[dict[str, object]]:
    today = date.today().isoformat()
    return [
        {
            "Status": ACTION_STATUS_LABELS[item.status],
            "Description": item.description,
            "Due date": item.due_date,
            "Overdue": bool(item.due_date and item.due_date < today and item.status != ActionItemStatus.DONE),
        }
        for item in action_items
    ]


def conversation_link_rows(links: tuple[ProjectConversationLink, ...]) -> list[dict[str, object]]:
    return [
        {
            "Conversation": link.title or "Missing conversation",
            "Conversation ID": link.conversation_id,
            "Linked": link.created_at[:19],
            "Updated": (link.updated_at or "")[:19],
            "Status": "Missing reference" if link.missing_reference else "Linked",
        }
        for link in links
    ]


def comparison_link_rows(links: tuple[ProjectComparisonLink, ...]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for link in links:
        metadata = link.metadata or {}
        products = metadata.get("products")
        recommendation = metadata.get("recommendation")
        recommendation_summary = ""
        if isinstance(recommendation, dict):
            recommendation_summary = str(recommendation.get("summary") or "")
        rows.append(
            {
                "Title": link.title,
                "Products": ", ".join(str(product) for product in products) if isinstance(products, list) else "",
                "Recommendation": recommendation_summary,
                "Linked": link.created_at[:19],
                "Status": "Malformed metadata" if link.malformed_metadata else "Linked",
            }
        )
    return rows


def deterministic_summary_markdown(summary: ProjectSummary) -> str:
    project = summary.project
    profile = summary.profile or ProjectApplicationProfile(project_id=project.id)
    technical_risks = [note.content for note in summary.notes if note.note_type.value == "technical_risk"]
    open_questions = [note.content for note in summary.notes if note.note_type.value == "open_question"]
    open_actions = [item.description for item in summary.action_items if item.status != ActionItemStatus.DONE]
    lines = [
        f"**Customer:** {summary.customer.name}",
        f"**Project:** {project.title}",
        f"**Status:** {PROJECT_STATUS_LABELS[project.status]}",
        f"**Application:** {project.application or 'Not provided'}",
        f"**Substrates:** {profile.substrate_a or 'Not provided'} / {profile.substrate_b or 'Not provided'}",
        f"**Major constraints:** {major_constraints(profile)}",
        f"**Linked conversations:** {len(summary.conversations)}",
        f"**Linked comparisons:** {len(summary.comparisons)}",
        f"**Technical risks:** {len(technical_risks)}",
        f"**Open questions:** {len(open_questions)}",
        f"**Open action items:** {len(open_actions)}",
        f"**Last updated:** {project.updated_at[:19]}",
    ]
    if summary.missing_critical_information:
        lines.append(f"**Missing critical information:** {', '.join(summary.missing_critical_information)}")
    return "\n\n".join(lines)


def major_constraints(profile: ProjectApplicationProfile) -> str:
    values = [
        profile.cure_constraints,
        profile.service_temperature,
        profile.environmental_exposure,
        profile.production_constraints,
        profile.regulatory_requirements,
    ]
    return "; ".join(value for value in values if value) or "Not provided"
