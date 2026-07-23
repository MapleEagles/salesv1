from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ComparisonCriterion:
    id: str
    display_name: str
    description: str
    expected_evidence_type: str
    unit_guidance: str


CRITERIA: tuple[ComparisonCriterion, ...] = (
    ComparisonCriterion("substrate_compatibility", "Substrate Compatibility", "Evidence that a product is compatible with stated substrates.", "substrate/application statements", "Do not infer compatibility from unrelated use cases."),
    ComparisonCriterion("viscosity", "Viscosity", "Viscosity or flow behavior stated by sources.", "numeric viscosity or descriptive viscosity", "Preserve source units; do not convert unless source supports conversion."),
    ComparisonCriterion("cure_mechanism", "Cure Mechanism", "How the adhesive cures.", "cure chemistry/mechanism", "Use source wording."),
    ComparisonCriterion("fixture_time", "Fixture Time", "Time to handling or fixture strength.", "time value", "Preserve source conditions and units."),
    ComparisonCriterion("full_cure_time", "Full Cure Time", "Time to full cure.", "time value", "Preserve source conditions and units."),
    ComparisonCriterion("service_temperature", "Service Temperature", "Stated service temperature or operating range.", "temperature range", "Preserve ℃/°F as stated; do not convert unsupported units."),
    ComparisonCriterion("bond_strength", "Bond Strength", "Strength values or qualitative strength claims.", "strength value/test method", "Include test method and substrate when available."),
    ComparisonCriterion("flexibility", "Flexibility", "Flexibility, elongation, modulus, or movement capability.", "mechanical behavior", "Do not infer flexibility from product family alone."),
    ComparisonCriterion("gap_filling", "Gap Filling", "Gap filling or bondline thickness capability.", "gap/bondline value", "Preserve source units."),
    ComparisonCriterion("environmental_resistance", "Environmental Resistance", "Resistance to water, heat, chemicals, humidity, UV, or aging.", "environmental resistance statement", "Keep exposure conditions attached to claims."),
    ComparisonCriterion("surface_preparation", "Surface Preparation", "Required cleaning, abrasion, primer, or activation.", "process instruction", "Do not add unstated preparation steps."),
    ComparisonCriterion("mixing_ratio", "Mixing Ratio", "Mix ratio for two-part systems.", "ratio", "Preserve source ratio such as A:B = 100:8."),
    ComparisonCriterion("application_method", "Application Method", "Dispensing, spraying, brushing, bead, film, or assembly method.", "application instruction", "Use source-supported methods only."),
    ComparisonCriterion("packaging", "Packaging", "Package forms or sizes.", "packaging statement", "Do not infer availability."),
    ComparisonCriterion("shelf_life", "Shelf Life", "Shelf life or usable storage period.", "duration value", "Include storage conditions when available."),
    ComparisonCriterion("storage", "Storage", "Storage temperature or condition.", "storage instruction", "Preserve source wording and units."),
    ComparisonCriterion("safety_handling", "Safety and Handling", "Safety, PPE, ventilation, handling, SDS/TDS caveats.", "safety/handling statement", "Do not invent hazard classifications; recommend current SDS where needed."),
    ComparisonCriterion("certifications_approvals", "Certifications or Approvals", "Formal approvals, standards, or certifications.", "certification/approval statement", "Do not treat marketing language as formal certification."),
)

DEFAULT_CRITERIA_IDS: tuple[str, ...] = (
    "substrate_compatibility",
    "cure_mechanism",
    "service_temperature",
    "bond_strength",
    "environmental_resistance",
    "surface_preparation",
    "safety_handling",
)


def criteria_catalog() -> tuple[ComparisonCriterion, ...]:
    return CRITERIA


def get_criterion(criterion_id: str) -> ComparisonCriterion:
    for criterion in CRITERIA:
        if criterion.id == criterion_id:
            return criterion
    raise ValueError("Unknown comparison criterion.")
