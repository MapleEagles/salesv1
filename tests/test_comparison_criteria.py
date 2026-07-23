from __future__ import annotations

from src.comparison.criteria import DEFAULT_CRITERIA_IDS, criteria_catalog, get_criterion


REQUIRED_NAMES = {
    "Substrate Compatibility",
    "Viscosity",
    "Cure Mechanism",
    "Fixture Time",
    "Full Cure Time",
    "Service Temperature",
    "Bond Strength",
    "Flexibility",
    "Gap Filling",
    "Environmental Resistance",
    "Surface Preparation",
    "Mixing Ratio",
    "Application Method",
    "Packaging",
    "Shelf Life",
    "Storage",
    "Safety and Handling",
    "Certifications or Approvals",
}


def test_required_criteria_exist_with_unique_ids() -> None:
    criteria = criteria_catalog()

    assert {criterion.display_name for criterion in criteria} == REQUIRED_NAMES
    assert len({criterion.id for criterion in criteria}) == len(criteria)


def test_default_criteria_are_valid() -> None:
    catalog_ids = {criterion.id for criterion in criteria_catalog()}

    assert set(DEFAULT_CRITERIA_IDS).issubset(catalog_ids)
    assert DEFAULT_CRITERIA_IDS


def test_unit_guidance_is_present_where_relevant() -> None:
    relevant = ["viscosity", "fixture_time", "full_cure_time", "service_temperature", "mixing_ratio"]

    for criterion_id in relevant:
        assert get_criterion(criterion_id).unit_guidance
