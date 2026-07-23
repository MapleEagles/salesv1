from __future__ import annotations

import csv
import io
from datetime import date

from src.customers.models import ACTION_STATUS_LABELS, ActionItemStatus
from src.customers.export.models import ExportableCustomerProject
from src.customers.export.sanitization import sanitize_export_text


ACTION_CSV_COLUMNS = (
    "customer",
    "project",
    "action_description",
    "action_status",
    "due_date",
    "overdue",
    "created_at",
    "updated_at",
)


def export_action_items_csv(report: ExportableCustomerProject) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=ACTION_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    today = date.today().isoformat()
    for item in report.action_items:
        writer.writerow(
            {
                "customer": sanitize_export_text(report.customer.name),
                "project": sanitize_export_text(report.project.title),
                "action_description": sanitize_export_text(item.description),
                "action_status": ACTION_STATUS_LABELS[item.status],
                "due_date": sanitize_export_text(item.due_date),
                "overdue": "Yes" if item.due_date and item.due_date < today and item.status != ActionItemStatus.DONE else "No",
                "created_at": sanitize_export_text(item.created_at),
                "updated_at": sanitize_export_text(item.updated_at),
            }
        )
    return output.getvalue().encode("utf-8-sig")
