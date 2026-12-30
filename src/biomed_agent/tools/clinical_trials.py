"""ClinicalTrials.gov API v2 tool."""

from __future__ import annotations

from typing import Any

from biomed_agent.http_client import get_with_retry

CLINICAL_TRIALS_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"


def search_clinical_trials(
    condition: str,
    intervention: str = "",
    status: str = "",
    limit: int = 5,
) -> dict[str, Any]:
    """Query ClinicalTrials.gov API v2 for trials matching a condition and optional drug/target.

    Args:
        condition: Disease or condition, e.g. 'focal epilepsy' or 'glioblastoma'.
        intervention: Optional drug, biologic, or target name, e.g. 'cenobamate'.
        status: Optional overall status filter, e.g. 'RECRUITING', 'COMPLETED', 'ACTIVE_NOT_RECRUITING'.
        limit: Maximum number of studies to return (1-20).
    """
    params: dict[str, Any] = {
        "query.cond": condition,
        "pageSize": limit,
        "format": "json",
    }
    if intervention:
        params["query.intr"] = intervention
    if status:
        params["filter.overallStatus"] = status

    resp = get_with_retry(CLINICAL_TRIALS_BASE_URL, params=params, timeout=15.0)
    payload = resp.json()
    studies = payload.get("studies", [])

    results: list[dict[str, Any]] = []
    for study in studies:
        proto = study.get("protocolSection", {})
        ident = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        design = proto.get("designModule", {})
        sponsor_mod = proto.get("sponsorCollaboratorsModule", {})
        outcomes_mod = proto.get("outcomesModule", {})
        arms_mod = proto.get("armsInterventionsModule", {})

        nct_id = ident.get("nctId", "")
        primary_outcomes = [
            {
                "measure": o.get("measure"),
                "time_frame": o.get("timeFrame"),
            }
            for o in outcomes_mod.get("primaryOutcomes", [])[:3]
        ]
        interventions = [
            f"{i.get('type', 'OTHER')}: {i.get('name', '')}"
            for i in arms_mod.get("interventions", [])[:5]
        ]

        results.append(
            {
                "nct_id": nct_id,
                "url": f"https://clinicaltrials.gov/study/{nct_id}" if nct_id else "",
                "title": ident.get("briefTitle"),
                "status": status_mod.get("overallStatus"),
                "phases": design.get("phases", []),
                "enrollment": design.get("enrollmentInfo", {}).get("count"),
                "sponsor": sponsor_mod.get("leadSponsor", {}).get("name"),
                "start_date": status_mod.get("startDateStruct", {}).get("date"),
                "completion_date": status_mod.get("primaryCompletionDateStruct", {}).get("date"),
                "interventions": interventions,
                "primary_outcomes": primary_outcomes,
            }
        )

    return {
        "source": "ClinicalTrials.gov API v2",
        "query": {"condition": condition, "intervention": intervention, "status": status},
        "count": len(results),
        "trials": results,
    }
