"""EBI ChEMBL REST API tool for targets, drug mechanisms, and bioactivity (IC50/Ki/EC50)."""

from __future__ import annotations

from typing import Any

from biomed_agent.http_client import get_with_retry

CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"


def search_chembl_target(
    query: str,
    organism: str = "Homo sapiens",
    limit: int = 5,
    include_bioactivity: bool = True,
) -> dict[str, Any]:
    """Search EBI ChEMBL for a biological target (e.g. 'SCN1A', 'Nav1.1', 'EGFR', 'KRAS')
    and return target ChEMBL IDs, known drug mechanisms of action, and top IC50/Ki bioactivities.

    Args:
        query: Gene symbol, protein name, or target keyword, e.g. 'SCN1A', 'Nav1.1', 'EGFR'.
        organism: Organism filter (default 'Homo sapiens'). Pass empty string for all organisms.
        limit: Maximum number of targets/records to return (1-10).
        include_bioactivity: Whether to also fetch representative IC50/Ki/EC50 bioactivity data.
    """
    target_resp = get_with_retry(
        f"{CHEMBL_BASE_URL}/target/search.json",
        params={"q": query, "limit": max(limit * 2, 10)},
        timeout=20.0,
    )
    raw_targets = target_resp.json().get("targets", [])

    filtered = [
        t
        for t in raw_targets
        if not organism or (t.get("organism") or "").lower() == organism.lower()
    ]
    if not filtered:
        filtered = raw_targets
    selected_targets = filtered[:limit]

    targets_out: list[dict[str, Any]] = []
    for tgt in selected_targets:
        chembl_id = tgt.get("target_chembl_id", "")
        targets_out.append(
            {
                "target_chembl_id": chembl_id,
                "url": f"https://www.ebi.ac.uk/chembl/target_report_card/{chembl_id}/" if chembl_id else "",
                "pref_name": tgt.get("pref_name"),
                "target_type": tgt.get("target_type"),
                "organism": tgt.get("organism"),
            }
        )

    mechanisms_out: list[dict[str, Any]] = []
    bioactivities_out: list[dict[str, Any]] = []

    # Fetch mechanisms & bioactivities for the top matched target(s)
    if targets_out:
        top_target_ids = [t["target_chembl_id"] for t in targets_out[:2] if t["target_chembl_id"]]

        for tid in top_target_ids:
            try:
                mech_resp = get_with_retry(
                    f"{CHEMBL_BASE_URL}/mechanism.json",
                    params={"target_chembl_id": tid, "limit": limit},
                    timeout=20.0,
                )
                for m in mech_resp.json().get("mechanisms", []):
                    mol_id = m.get("molecule_chembl_id", "")
                    mechanisms_out.append(
                        {
                            "target_chembl_id": tid,
                            "molecule_chembl_id": mol_id,
                            "molecule_url": (
                                f"https://www.ebi.ac.uk/chembl/compound_report_card/{mol_id}/"
                                if mol_id
                                else ""
                            ),
                            "mechanism_of_action": m.get("mechanism_of_action"),
                            "action_type": m.get("action_type"),
                            "max_phase": m.get("max_phase"),
                        }
                    )
            except Exception:
                pass

            if include_bioactivity and len(bioactivities_out) < limit:
                try:
                    act_resp = get_with_retry(
                        f"{CHEMBL_BASE_URL}/activity.json",
                        params={
                            "target_chembl_id": tid,
                            "standard_type__in": "IC50,Ki,EC50",
                            "standard_units": "nM",
                            "limit": limit,
                        },
                        timeout=20.0,
                    )
                    for a in act_resp.json().get("activities", []):
                        mol_id = a.get("molecule_chembl_id", "")
                        bioactivities_out.append(
                            {
                                "target_chembl_id": tid,
                                "molecule_chembl_id": mol_id,
                                "molecule_pref_name": a.get("molecule_pref_name"),
                                "standard_type": a.get("standard_type"),
                                "standard_relation": a.get("standard_relation"),
                                "standard_value": a.get("standard_value"),
                                "standard_units": a.get("standard_units"),
                                "pchembl_value": a.get("pchembl_value"),
                                "assay_chembl_id": a.get("assay_chembl_id"),
                            }
                        )
                except Exception:
                    pass

    return {
        "source": "EBI ChEMBL REST API",
        "query": query,
        "organism": organism,
        "target_count": len(targets_out),
        "targets": targets_out,
        "mechanisms": mechanisms_out[:limit],
        "bioactivities": bioactivities_out[:limit],
    }
