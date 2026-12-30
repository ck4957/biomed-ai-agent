"""Live integration tests against the four public biomedical APIs (no API keys required)."""

from __future__ import annotations

import pytest

from biomed_agent.tools.chembl import search_chembl_target
from biomed_agent.tools.clinical_trials import search_clinical_trials
from biomed_agent.tools.openfda import get_drug_safety_label
from biomed_agent.tools.pubmed import search_pubmed

pytestmark = pytest.mark.live_api


def test_live_clinical_trials_cenobamate() -> None:
    data = search_clinical_trials(condition="focal epilepsy", intervention="cenobamate", limit=3)
    assert data["count"] >= 1
    first = data["trials"][0]
    assert first["nct_id"].startswith("NCT")
    assert first["url"].startswith("https://clinicaltrials.gov/study/NCT")


def test_live_pubmed_cenobamate() -> None:
    data = search_pubmed(query="cenobamate focal epilepsy", limit=3)
    assert data["count"] >= 1
    first = data["articles"][0]
    assert first["pmid"].isdigit()
    assert first["citation_id"].startswith("PMID:")


def test_live_openfda_cenobamate_label() -> None:
    data = get_drug_safety_label(drug_name="cenobamate", limit=1)
    assert data["count"] >= 1
    label = data["labels"][0]
    assert label["indications_and_usage"] or label["warnings_and_cautions"]


def test_live_chembl_scn1a_target() -> None:
    data = search_chembl_target(query="SCN1A", organism="Homo sapiens", limit=3)
    assert data["target_count"] >= 1
    assert data["targets"][0]["target_chembl_id"].startswith("CHEMBL")
