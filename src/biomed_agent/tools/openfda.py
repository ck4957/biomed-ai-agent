"""OpenFDA Drug Labeling API tool."""

from __future__ import annotations

from typing import Any

import httpx

from biomed_agent.http_client import get_with_retry

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"


def _truncate_field(values: list[str] | None, max_chars: int = 800) -> str:
    if not values:
        return ""
    joined = " ".join(v.strip() for v in values if v and v.strip())
    if len(joined) <= max_chars:
        return joined
    return joined[:max_chars].rstrip() + "..."


def get_drug_safety_label(drug_name: str, limit: int = 2) -> dict[str, Any]:
    """Query OpenFDA Drug Labeling API for approved indications, mechanism of action,
    boxed warnings, warnings/precautions, and adverse reactions.

    Args:
        drug_name: Brand or generic drug name, e.g. 'cenobamate', 'xcopri', 'osimertinib'.
        limit: Maximum number of FDA label records to return (1-5).
    """
    cleaned = drug_name.strip().replace('"', "")
    search_expr = (
        f'openfda.generic_name:"{cleaned}" OR openfda.brand_name:"{cleaned}" '
        f'OR openfda.substance_name:"{cleaned}"'
    )

    try:
        resp = get_with_retry(
            OPENFDA_LABEL_URL,
            params={"search": search_expr, "limit": limit},
            timeout=15.0,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return {
                "source": "OpenFDA Drug Labeling API",
                "drug_name": drug_name,
                "count": 0,
                "labels": [],
                "note": f"No FDA drug label found for '{drug_name}'.",
            }
        raise

    raw_results = resp.json().get("results", [])
    labels: list[dict[str, Any]] = []
    for rec in raw_results:
        openfda = rec.get("openfda", {})
        set_id = rec.get("set_id", "")
        labels.append(
            {
                "set_id": set_id,
                "dailymed_url": (
                    f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"
                    if set_id
                    else ""
                ),
                "brand_names": openfda.get("brand_name", [])[:3],
                "generic_names": openfda.get("generic_name", [])[:3],
                "manufacturer": openfda.get("manufacturer_name", [])[:2],
                "route": openfda.get("route", [])[:3],
                "effective_time": rec.get("effective_time"),
                "indications_and_usage": _truncate_field(rec.get("indications_and_usage"), 800),
                "mechanism_of_action": _truncate_field(rec.get("mechanism_of_action"), 700),
                "boxed_warning": _truncate_field(rec.get("boxed_warning"), 700),
                "warnings_and_cautions": _truncate_field(
                    rec.get("warnings_and_cautions") or rec.get("warnings"), 700
                ),
                "adverse_reactions": _truncate_field(rec.get("adverse_reactions"), 700),
                "contraindications": _truncate_field(rec.get("contraindications"), 500),
            }
        )

    return {
        "source": "OpenFDA Drug Labeling API",
        "drug_name": drug_name,
        "count": len(labels),
        "labels": labels,
    }
