from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.customers.models import (
    ActionItemStatus,
    Customer,
    CustomerProject,
    ProjectActionItem,
    ProjectApplicationProfile,
    ProjectComparisonLink,
    ProjectConversationLink,
    ProjectNote,
    ProjectNoteType,
    ProjectStatus,
)
from src.database import connect_database, initialize_database


class CustomerRepositoryError(RuntimeError):
    pass


class CustomerRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def initialize(self) -> None:
        initialize_database(self.database_path)

    def create_customer(
        self,
        name: str,
        company_name: str = "",
        contact_name: str = "",
        email: str = "",
        phone: str = "",
        notes: str = "",
    ) -> Customer:
        self.initialize()
        customer_id = uuid.uuid4().hex
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO customers (id, name, company_name, contact_name, email, phone, notes, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (customer_id, name, company_name, contact_name, email, phone, notes, now, now),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to create customer.") from exc
        loaded = self.get_customer(customer_id)
        if loaded is None:
            raise CustomerRepositoryError("Unable to load created customer.")
        return loaded

    def list_customers(self) -> list[Customer]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT c.id, c.name, c.company_name, c.contact_name, c.email, c.phone, c.notes,
                           c.created_at, c.updated_at, COUNT(p.id) AS project_count
                    FROM customers c
                    LEFT JOIN customer_projects p ON p.customer_id = c.id
                    GROUP BY c.id
                    ORDER BY c.updated_at DESC, c.name COLLATE NOCASE ASC, c.id ASC
                    """
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to list customers.") from exc
        return [_customer_from_row(row) for row in rows]

    def get_customer(self, customer_id: str) -> Customer | None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                row = connection.execute(
                    """
                    SELECT c.id, c.name, c.company_name, c.contact_name, c.email, c.phone, c.notes,
                           c.created_at, c.updated_at, COUNT(p.id) AS project_count
                    FROM customers c
                    LEFT JOIN customer_projects p ON p.customer_id = c.id
                    WHERE c.id = ?
                    GROUP BY c.id
                    """,
                    (customer_id,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to load customer.") from exc
        return _customer_from_row(row) if row else None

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
        self.initialize()
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute(
                    """
                    UPDATE customers
                    SET name = ?, company_name = ?, contact_name = ?, email = ?, phone = ?, notes = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, company_name, contact_name, email, phone, notes, now, customer_id),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to update customer.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Customer was not found.")
        loaded = self.get_customer(customer_id)
        if loaded is None:
            raise CustomerRepositoryError("Customer was not found.")
        return loaded

    def delete_customer(self, customer_id: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                project_count = int(
                    connection.execute(
                        "SELECT COUNT(*) AS count FROM customer_projects WHERE customer_id = ?",
                        (customer_id,),
                    ).fetchone()["count"]
                )
                if project_count:
                    raise CustomerRepositoryError("Customer has projects and cannot be deleted.")
                cursor = connection.execute("DELETE FROM customers WHERE id = ?", (customer_id,))
                connection.commit()
        except CustomerRepositoryError:
            raise
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to delete customer.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Customer was not found.")

    def create_project(
        self,
        customer_id: str,
        title: str,
        status: ProjectStatus,
        description: str = "",
        application: str = "",
    ) -> CustomerProject:
        self.initialize()
        project_id = uuid.uuid4().hex
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO customer_projects (id, customer_id, title, status, description, application, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, customer_id, title, status.value, description, application, now, now),
                )
                connection.execute("UPDATE customers SET updated_at = ? WHERE id = ?", (now, customer_id))
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise CustomerRepositoryError("Unable to create project for the selected customer.") from exc
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to create project.") from exc
        loaded = self.get_project(project_id)
        if loaded is None:
            raise CustomerRepositoryError("Unable to load created project.")
        return loaded

    def list_projects(self, customer_id: str | None = None) -> list[CustomerProject]:
        self.initialize()
        sql = """
            SELECT id, customer_id, title, status, description, application, created_at, updated_at
            FROM customer_projects
        """
        params: tuple[str, ...] = ()
        if customer_id:
            sql += " WHERE customer_id = ?"
            params = (customer_id,)
        sql += " ORDER BY updated_at DESC, title COLLATE NOCASE ASC, id ASC"
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(sql, params).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to list projects.") from exc
        return [_project_from_row(row) for row in rows]

    def get_project(self, project_id: str) -> CustomerProject | None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                row = connection.execute(
                    """
                    SELECT id, customer_id, title, status, description, application, created_at, updated_at
                    FROM customer_projects
                    WHERE id = ?
                    """,
                    (project_id,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to load project.") from exc
        return _project_from_row(row) if row else None

    def update_project(
        self,
        project_id: str,
        title: str,
        status: ProjectStatus,
        description: str = "",
        application: str = "",
    ) -> CustomerProject:
        self.initialize()
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute(
                    """
                    UPDATE customer_projects
                    SET title = ?, status = ?, description = ?, application = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (title, status.value, description, application, now, project_id),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to update project.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Project was not found.")
        loaded = self.get_project(project_id)
        if loaded is None:
            raise CustomerRepositoryError("Project was not found.")
        return loaded

    def delete_project(self, project_id: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute("DELETE FROM customer_projects WHERE id = ?", (project_id,))
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to delete project.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Project was not found.")

    def save_profile(self, profile: ProjectApplicationProfile) -> ProjectApplicationProfile:
        self.initialize()
        now = utc_now_iso()
        created_at = profile.created_at or now
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO project_application_profiles (
                        project_id, substrate_a, substrate_b, surface_condition, application_method, bond_gap,
                        cure_constraints, fixture_time_requirement, service_temperature, environmental_exposure,
                        flexibility_requirement, production_speed, production_constraints, regulatory_requirements,
                        annual_volume, additional_context, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_id) DO UPDATE SET
                        substrate_a = excluded.substrate_a,
                        substrate_b = excluded.substrate_b,
                        surface_condition = excluded.surface_condition,
                        application_method = excluded.application_method,
                        bond_gap = excluded.bond_gap,
                        cure_constraints = excluded.cure_constraints,
                        fixture_time_requirement = excluded.fixture_time_requirement,
                        service_temperature = excluded.service_temperature,
                        environmental_exposure = excluded.environmental_exposure,
                        flexibility_requirement = excluded.flexibility_requirement,
                        production_speed = excluded.production_speed,
                        production_constraints = excluded.production_constraints,
                        regulatory_requirements = excluded.regulatory_requirements,
                        annual_volume = excluded.annual_volume,
                        additional_context = excluded.additional_context,
                        updated_at = excluded.updated_at
                    """,
                    (
                        profile.project_id,
                        profile.substrate_a,
                        profile.substrate_b,
                        profile.surface_condition,
                        profile.application_method,
                        profile.bond_gap,
                        profile.cure_constraints,
                        profile.fixture_time_requirement,
                        profile.service_temperature,
                        profile.environmental_exposure,
                        profile.flexibility_requirement,
                        profile.production_speed,
                        profile.production_constraints,
                        profile.regulatory_requirements,
                        profile.annual_volume,
                        profile.additional_context,
                        created_at,
                        now,
                    ),
                )
                connection.execute("UPDATE customer_projects SET updated_at = ? WHERE id = ?", (now, profile.project_id))
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise CustomerRepositoryError("Unable to save profile for the selected project.") from exc
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to save application profile.") from exc
        loaded = self.get_profile(profile.project_id)
        if loaded is None:
            raise CustomerRepositoryError("Unable to load saved profile.")
        return loaded

    def get_profile(self, project_id: str) -> ProjectApplicationProfile | None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                row = connection.execute(
                    """
                    SELECT project_id, substrate_a, substrate_b, surface_condition, application_method, bond_gap,
                           cure_constraints, fixture_time_requirement, service_temperature, environmental_exposure,
                           flexibility_requirement, production_speed, production_constraints, regulatory_requirements,
                           annual_volume, additional_context, created_at, updated_at
                    FROM project_application_profiles
                    WHERE project_id = ?
                    """,
                    (project_id,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to load application profile.") from exc
        return _profile_from_row(row) if row else None

    def link_conversation(self, project_id: str, conversation_id: str) -> None:
        self.initialize()
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO project_conversations (project_id, conversation_id, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (project_id, conversation_id, now),
                )
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise CustomerRepositoryError("Unable to link conversation to project.") from exc
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to link conversation.") from exc

    def unlink_conversation(self, project_id: str, conversation_id: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    "DELETE FROM project_conversations WHERE project_id = ? AND conversation_id = ?",
                    (project_id, conversation_id),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to unlink conversation.") from exc

    def list_conversation_links(self, project_id: str) -> list[ProjectConversationLink]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT pc.project_id, pc.conversation_id, pc.created_at,
                           cc.title, cc.updated_at
                    FROM project_conversations pc
                    LEFT JOIN chat_conversations cc ON cc.id = pc.conversation_id
                    WHERE pc.project_id = ?
                    ORDER BY pc.created_at ASC, pc.conversation_id ASC
                    """,
                    (project_id,),
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to list linked conversations.") from exc
        return [_conversation_link_from_row(row) for row in rows]

    def link_comparison(
        self,
        project_id: str,
        title: str,
        conversation_id: str | None = None,
        message_id: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.initialize()
        now = utc_now_iso()
        try:
            metadata_json = json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True)
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO project_comparisons (
                        project_id, conversation_id, message_id, title, metadata_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, conversation_id, message_id, title, metadata_json, now),
                )
                connection.commit()
        except (TypeError, ValueError) as exc:
            raise CustomerRepositoryError("Unable to serialize comparison metadata.") from exc
        except sqlite3.IntegrityError as exc:
            raise CustomerRepositoryError("Unable to link comparison to project.") from exc
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to link comparison.") from exc

    def unlink_comparison(self, project_id: str, title: str, created_at: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    "DELETE FROM project_comparisons WHERE project_id = ? AND title = ? AND created_at = ?",
                    (project_id, title, created_at),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to unlink comparison.") from exc

    def list_comparison_links(self, project_id: str) -> list[ProjectComparisonLink]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT project_id, conversation_id, message_id, title, metadata_json, created_at
                    FROM project_comparisons
                    WHERE project_id = ?
                    ORDER BY created_at ASC, title COLLATE NOCASE ASC
                    """,
                    (project_id,),
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to list linked comparisons.") from exc
        return [_comparison_link_from_row(row) for row in rows]

    def create_note(self, project_id: str, note_type: ProjectNoteType, content: str) -> ProjectNote:
        self.initialize()
        note_id = uuid.uuid4().hex
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO project_notes (id, project_id, note_type, content, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (note_id, project_id, note_type.value, content, now, now),
                )
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise CustomerRepositoryError("Unable to create note for the selected project.") from exc
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to create note.") from exc
        return self.get_note(note_id)

    def get_note(self, note_id: str) -> ProjectNote:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                row = connection.execute(
                    "SELECT id, project_id, note_type, content, created_at, updated_at FROM project_notes WHERE id = ?",
                    (note_id,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to load note.") from exc
        if row is None:
            raise CustomerRepositoryError("Note was not found.")
        return _note_from_row(row)

    def list_notes(self, project_id: str) -> list[ProjectNote]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT id, project_id, note_type, content, created_at, updated_at
                    FROM project_notes
                    WHERE project_id = ?
                    ORDER BY created_at ASC, id ASC
                    """,
                    (project_id,),
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to list notes.") from exc
        return [_note_from_row(row) for row in rows]

    def update_note(self, note_id: str, note_type: ProjectNoteType, content: str) -> ProjectNote:
        self.initialize()
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute(
                    "UPDATE project_notes SET note_type = ?, content = ?, updated_at = ? WHERE id = ?",
                    (note_type.value, content, now, note_id),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to update note.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Note was not found.")
        return self.get_note(note_id)

    def delete_note(self, note_id: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute("DELETE FROM project_notes WHERE id = ?", (note_id,))
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to delete note.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Note was not found.")

    def create_action_item(
        self,
        project_id: str,
        description: str,
        status: ActionItemStatus = ActionItemStatus.OPEN,
        due_date: str = "",
    ) -> ProjectActionItem:
        self.initialize()
        action_id = uuid.uuid4().hex
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                connection.execute(
                    """
                    INSERT INTO project_action_items (id, project_id, description, status, due_date, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (action_id, project_id, description, status.value, due_date, now, now),
                )
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise CustomerRepositoryError("Unable to create action item for the selected project.") from exc
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to create action item.") from exc
        return self.get_action_item(action_id)

    def get_action_item(self, action_id: str) -> ProjectActionItem:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                row = connection.execute(
                    """
                    SELECT id, project_id, description, status, due_date, created_at, updated_at
                    FROM project_action_items
                    WHERE id = ?
                    """,
                    (action_id,),
                ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to load action item.") from exc
        if row is None:
            raise CustomerRepositoryError("Action item was not found.")
        return _action_item_from_row(row)

    def list_action_items(self, project_id: str) -> list[ProjectActionItem]:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                rows = connection.execute(
                    """
                    SELECT id, project_id, description, status, due_date, created_at, updated_at
                    FROM project_action_items
                    WHERE project_id = ?
                    ORDER BY
                        CASE status
                            WHEN 'open' THEN 1
                            WHEN 'in_progress' THEN 2
                            WHEN 'blocked' THEN 3
                            WHEN 'done' THEN 4
                            ELSE 5
                        END,
                        due_date = '',
                        due_date ASC,
                        created_at ASC,
                        id ASC
                    """,
                    (project_id,),
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to list action items.") from exc
        return [_action_item_from_row(row) for row in rows]

    def update_action_item(
        self,
        action_id: str,
        description: str,
        status: ActionItemStatus,
        due_date: str = "",
    ) -> ProjectActionItem:
        self.initialize()
        now = utc_now_iso()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute(
                    """
                    UPDATE project_action_items
                    SET description = ?, status = ?, due_date = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (description, status.value, due_date, now, action_id),
                )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to update action item.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Action item was not found.")
        return self.get_action_item(action_id)

    def delete_action_item(self, action_id: str) -> None:
        self.initialize()
        try:
            with connect_database(self.database_path) as connection:
                cursor = connection.execute("DELETE FROM project_action_items WHERE id = ?", (action_id,))
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise CustomerRepositoryError("Unable to delete action item.") from exc
        if cursor.rowcount == 0:
            raise CustomerRepositoryError("Action item was not found.")


def _customer_from_row(row: sqlite3.Row) -> Customer:
    return Customer(
        id=row["id"],
        name=row["name"],
        company_name=row["company_name"] or "",
        contact_name=row["contact_name"] or "",
        email=row["email"] or "",
        phone=row["phone"] or "",
        notes=row["notes"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        project_count=int(row["project_count"] or 0),
    )


def _project_from_row(row: sqlite3.Row) -> CustomerProject:
    return CustomerProject(
        id=row["id"],
        customer_id=row["customer_id"],
        title=row["title"],
        status=ProjectStatus(row["status"]),
        description=row["description"] or "",
        application=row["application"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _profile_from_row(row: sqlite3.Row) -> ProjectApplicationProfile:
    return ProjectApplicationProfile(
        project_id=row["project_id"],
        substrate_a=row["substrate_a"] or "",
        substrate_b=row["substrate_b"] or "",
        surface_condition=row["surface_condition"] or "",
        application_method=row["application_method"] or "",
        bond_gap=row["bond_gap"] or "",
        cure_constraints=row["cure_constraints"] or "",
        fixture_time_requirement=row["fixture_time_requirement"] or "",
        service_temperature=row["service_temperature"] or "",
        environmental_exposure=row["environmental_exposure"] or "",
        flexibility_requirement=row["flexibility_requirement"] or "",
        production_speed=row["production_speed"] or "",
        production_constraints=row["production_constraints"] or "",
        regulatory_requirements=row["regulatory_requirements"] or "",
        annual_volume=row["annual_volume"] or "",
        additional_context=row["additional_context"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _conversation_link_from_row(row: sqlite3.Row) -> ProjectConversationLink:
    return ProjectConversationLink(
        project_id=row["project_id"],
        conversation_id=row["conversation_id"],
        created_at=row["created_at"],
        title=row["title"],
        updated_at=row["updated_at"],
        missing_reference=row["title"] is None,
    )


def _comparison_link_from_row(row: sqlite3.Row) -> ProjectComparisonLink:
    metadata: dict[str, object] = {}
    malformed = False
    raw_metadata = row["metadata_json"]
    if raw_metadata:
        try:
            parsed = json.loads(raw_metadata)
            metadata = parsed if isinstance(parsed, dict) else {}
            malformed = not isinstance(parsed, dict)
        except json.JSONDecodeError:
            malformed = True
    return ProjectComparisonLink(
        project_id=row["project_id"],
        conversation_id=row["conversation_id"],
        message_id=row["message_id"],
        title=row["title"],
        metadata=metadata,
        malformed_metadata=malformed,
        created_at=row["created_at"],
    )


def _note_from_row(row: sqlite3.Row) -> ProjectNote:
    return ProjectNote(
        id=row["id"],
        project_id=row["project_id"],
        note_type=ProjectNoteType(row["note_type"]),
        content=row["content"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _action_item_from_row(row: sqlite3.Row) -> ProjectActionItem:
    return ProjectActionItem(
        id=row["id"],
        project_id=row["project_id"],
        description=row["description"],
        status=ActionItemStatus(row["status"]),
        due_date=row["due_date"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
