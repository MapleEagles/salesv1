from __future__ import annotations

from dataclasses import dataclass


DEFAULT_TEMPLATE_ID = "general_technical_answer"


@dataclass(frozen=True)
class TemplateField:
    id: str
    label: str
    required: bool = False
    placeholder: str = ""
    max_length: int = 800


@dataclass(frozen=True)
class AnswerTemplate:
    id: str
    display_name: str
    description: str
    fields: tuple[TemplateField, ...]
    output_sections: tuple[str, ...]
    grounding_requirements: tuple[str, ...]
    citation_expectations: tuple[str, ...]


TEMPLATES: tuple[AnswerTemplate, ...] = (
    AnswerTemplate(
        id=DEFAULT_TEMPLATE_ID,
        display_name="General Technical Answer",
        description="A direct grounded technical answer close to the standard chat behavior.",
        fields=(),
        output_sections=("Direct Answer", "Technical Details", "Important Limitations", "Sources"),
        grounding_requirements=("Use only retrieved evidence.", "State when evidence is insufficient."),
        citation_expectations=("Cite every substantive technical claim.",),
    ),
    AnswerTemplate(
        id="product_recommendation",
        display_name="Product Recommendation",
        description="Recommend a product or product family only when source evidence supports it.",
        fields=(
            TemplateField("material_a", "Substrate/material A"),
            TemplateField("material_b", "Substrate/material B"),
            TemplateField("application_conditions", "Application conditions"),
            TemplateField("temperature_range", "Temperature range"),
            TemplateField("cure_constraints", "Cure constraints"),
            TemplateField("production_process", "Production process"),
            TemplateField("regulatory_safety", "Regulatory or safety requirements"),
            TemplateField("customer_notes", "Customer notes"),
        ),
        output_sections=(
            "Recommended Product or Product Family",
            "Why It Fits",
            "Application Conditions",
            "Surface Preparation",
            "Cure Conditions",
            "Limitations and Risks",
            "Alternative Options",
            "Information Still Needed",
        ),
        grounding_requirements=(
            "Never invent a product.",
            "Only recommend products supported by retrieved evidence.",
            "Distinguish explicit evidence from inference.",
            "Do not claim suitability merely because a product was retrieved.",
        ),
        citation_expectations=("Cite each recommendation and limitation.",),
    ),
    AnswerTemplate(
        id="product_comparison",
        display_name="Product Comparison",
        description="Compare products or families using only evidence-supported criteria.",
        fields=(
            TemplateField("product_names", "Product names or product families", required=True),
            TemplateField("application_context", "Application context"),
            TemplateField("comparison_priorities", "Comparison priorities"),
        ),
        output_sections=(
            "Comparison Summary",
            "Side-by-Side Criteria",
            "Strengths",
            "Limitations",
            "Best-Fit Scenarios",
            "Missing Evidence",
            "Recommendation",
        ),
        grounding_requirements=(
            "Compare only criteria available in retrieved sources.",
            "Do not insert unsupported values.",
            "Do not invent approvals, certifications, or performance data.",
        ),
        citation_expectations=("Cite every compared attribute.",),
    ),
    AnswerTemplate(
        id="customer_email_draft",
        display_name="Customer Email Draft",
        description="Draft customer-ready prose while keeping sources separate in the UI.",
        fields=(
            TemplateField("customer_name", "Customer name"),
            TemplateField("company", "Company"),
            TemplateField("customer_question", "Customer question"),
            TemplateField("desired_tone", "Desired tone"),
            TemplateField("desired_length", "Desired length"),
            TemplateField("sales_engineer_notes", "Sales engineer notes"),
        ),
        output_sections=("Subject", "Email Body", "Technical Caveats", "Internal Notes"),
        grounding_requirements=(
            "Do not imply commercial commitments, warranties, approvals, or certifications unless supported.",
            "Keep customer-facing prose grounded and cautious.",
        ),
        citation_expectations=("Keep citations readable; source details are shown separately in the UI.",),
    ),
    AnswerTemplate(
        id="application_procedure",
        display_name="Application Procedure",
        description="Turn source-supported process evidence into an application procedure.",
        fields=(
            TemplateField("materials", "Materials or equipment context"),
            TemplateField("process_context", "Production or application process"),
            TemplateField("constraints", "Known constraints"),
        ),
        output_sections=(
            "Materials and Equipment",
            "Surface Preparation",
            "Mixing or Dispensing",
            "Application",
            "Assembly",
            "Cure",
            "Inspection",
            "Safety Notes",
            "Common Mistakes",
        ),
        grounding_requirements=("Only include steps supported by retrieved evidence.", "Clearly label missing parameters."),
        citation_expectations=("Cite each procedure step when source-backed.",),
    ),
    AnswerTemplate(
        id="troubleshooting_response",
        display_name="Troubleshooting Response",
        description="Structure failure analysis as causes, checks, and corrective actions.",
        fields=(
            TemplateField("observed_failure", "Observed failure"),
            TemplateField("substrates", "Substrates"),
            TemplateField("process_conditions", "Process conditions"),
            TemplateField("cure_conditions", "Cure conditions"),
            TemplateField("environmental_conditions", "Environmental conditions"),
            TemplateField("recent_changes", "Recent process changes"),
        ),
        output_sections=("Likely Causes", "Evidence", "Diagnostic Checks", "Corrective Actions", "Escalation Criteria", "Information Needed"),
        grounding_requirements=("Do not diagnose with certainty when evidence is incomplete.", "Separate likely causes from confirmed facts."),
        citation_expectations=("Cite evidence for each likely cause and action.",),
    ),
    AnswerTemplate(
        id="safety_handling_summary",
        display_name="Safety and Handling Summary",
        description="Summarize safety and handling only from retrieved documents.",
        fields=(TemplateField("product_or_material", "Product or material"), TemplateField("use_context", "Use context")),
        output_sections=(
            "Required PPE",
            "Ventilation",
            "Storage",
            "Handling",
            "Spill or Exposure Considerations",
            "Disposal",
            "Document Limitations",
        ),
        grounding_requirements=(
            "Only use safety information from retrieved documents.",
            "Recommend consulting current SDS/TDS where appropriate.",
            "Do not invent hazard classifications.",
        ),
        citation_expectations=("Cite every safety or handling claim.",),
    ),
    AnswerTemplate(
        id="sales_call_follow_up",
        display_name="Sales Call Follow-up Summary",
        description="Convert grounded evidence and meeting notes into a follow-up summary.",
        fields=(
            TemplateField("customer", "Customer"),
            TemplateField("meeting_notes", "Meeting notes"),
            TemplateField("application", "Application"),
            TemplateField("open_questions", "Open technical questions"),
            TemplateField("next_steps", "Next steps"),
        ),
        output_sections=(
            "Customer Need",
            "Application Summary",
            "Products Discussed",
            "Technical Risks",
            "Open Questions",
            "Action Items",
            "Follow-up Message",
        ),
        grounding_requirements=("Do not persist a separate CRM record.", "Do not invent products, risks, or commitments."),
        citation_expectations=("Cite product and technical-risk statements.",),
    ),
)


def template_catalog() -> tuple[AnswerTemplate, ...]:
    return TEMPLATES


def get_template(template_id: str) -> AnswerTemplate:
    for template in TEMPLATES:
        if template.id == template_id:
            return template
    raise ValueError("Unknown answer template.")
