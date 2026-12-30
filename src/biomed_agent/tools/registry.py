"""Tool registry with strict Pydantic v2 argument validation and OpenAI schema generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from biomed_agent.tools.chembl import search_chembl_target
from biomed_agent.tools.clinical_trials import search_clinical_trials
from biomed_agent.tools.openfda import get_drug_safety_label
from biomed_agent.tools.pubmed import search_pubmed
from biomed_agent.tools.rag_kb import search_biomed_knowledge_base


class SearchClinicalTrialsArgs(BaseModel):
    condition: str = Field(
        ...,
        min_length=2,
        description="Disease or medical condition, e.g. 'focal epilepsy' or 'non-small cell lung cancer'.",
    )
    intervention: str = Field(
        default="",
        description="Optional drug, biologic, or target name, e.g. 'cenobamate', 'osimertinib'.",
    )
    status: str = Field(
        default="",
        description="Optional trial status filter such as 'RECRUITING', 'COMPLETED', or 'ACTIVE_NOT_RECRUITING'.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of clinical trials to return (1-20).",
    )


class SearchPubMedArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        description="PubMed search query (supports MeSH terms and boolean operators).",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=15,
        description="Maximum number of peer-reviewed articles to return (1-15).",
    )
    sort: Literal["relevance", "pub_date"] = Field(
        default="relevance",
        description="Sort order: 'relevance' or 'pub_date'.",
    )


class GetDrugSafetyLabelArgs(BaseModel):
    drug_name: str = Field(
        ...,
        min_length=2,
        description="FDA-approved brand or generic drug name, e.g. 'cenobamate', 'xcopri', 'sotorasib'.",
    )
    limit: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Maximum number of FDA label records to return (1-5).",
    )


class SearchChemblTargetArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        description="Target gene symbol, protein name, or keyword, e.g. 'SCN1A', 'Nav1.1', 'EGFR', 'KRAS'.",
    )
    organism: str = Field(
        default="Homo sapiens",
        description="Organism filter (default 'Homo sapiens'). Pass empty string for any organism.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of targets/mechanisms/bioactivities to return (1-10).",
    )
    include_bioactivity: bool = Field(
        default=True,
        description="Whether to include IC50/Ki/EC50 bioactivity measurements in nM.",
    )


class SearchBiomedKnowledgeBaseArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        description=(
            "Semantic search query over the local Hybrid RAG Vector DB (e.g., "
            "'cenobamate slow titration DRESS mitigation' or 'KRAS G12C acquired resistance mechanisms')."
        ),
    )
    domain: Literal["", "all", "neuroscience", "oncology"] = Field(
        default="",
        description="Optional domain filter: 'neuroscience', 'oncology', or empty for all domains.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Maximum number of ranked chunks to return (1-10).",
    )
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = Field(
        default="hybrid",
        description="Retrieval strategy: 'hybrid' (Vector + BM25 RRF + rerank), 'vector', or 'bm25'.",
    )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[..., dict[str, Any]]

    def to_openai_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        # Strip Pydantic's top-level title for cleaner OpenAI function schemas
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def validate_and_call(self, raw_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate raw tool arguments with Pydantic before executing the underlying API call."""
        validated = self.args_model.model_validate(raw_args)
        validated_dict = validated.model_dump()
        output = self.func(**validated_dict)
        return validated_dict, output


TOOL_SPECS: dict[str, ToolSpec] = {
    "search_clinical_trials": ToolSpec(
        name="search_clinical_trials",
        description=(
            "Search ClinicalTrials.gov API v2 for active or completed clinical studies by disease "
            "condition and optional drug/intervention. Returns NCT IDs, phases, sponsors, enrollment, "
            "and primary endpoints."
        ),
        args_model=SearchClinicalTrialsArgs,
        func=search_clinical_trials,
    ),
    "search_pubmed": ToolSpec(
        name="search_pubmed",
        description=(
            "Search PubMed via NCBI E-utilities for peer-reviewed biomedical literature. "
            "Returns PMIDs, article titles, journals, publication dates, authors, and abstracts."
        ),
        args_model=SearchPubMedArgs,
        func=search_pubmed,
    ),
    "get_drug_safety_label": ToolSpec(
        name="get_drug_safety_label",
        description=(
            "Query the OpenFDA Drug Labeling API for an FDA-approved drug's indications, "
            "mechanism of action, boxed warnings, warnings/precautions, contraindications, "
            "and adverse reactions."
        ),
        args_model=GetDrugSafetyLabelArgs,
        func=get_drug_safety_label,
    ),
    "search_chembl_target": ToolSpec(
        name="search_chembl_target",
        description=(
            "Search the EBI ChEMBL REST API for a biological target (gene symbol or protein name). "
            "Returns Target ChEMBL IDs, known small-molecule mechanisms of action, and IC50/Ki/EC50 "
            "bioactivity measurements in nM."
        ),
        args_model=SearchChemblTargetArgs,
        func=search_chembl_target,
    ),
    "search_biomed_knowledge_base": ToolSpec(
        name="search_biomed_knowledge_base",
        description=(
            "Search the local Hybrid RAG Vector Database (Dense Cosine Embeddings + Okapi BM25 + "
            "Reciprocal Rank Fusion + Reranking) for curated clinical titration/monitoring protocols, "
            "resistance biology, and mechanism-of-action reference chunks with verifiable citations."
        ),
        args_model=SearchBiomedKnowledgeBaseArgs,
        func=search_biomed_knowledge_base,
    ),
}

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    name: spec.func for name, spec in TOOL_SPECS.items()
}

TOOL_SCHEMAS: list[dict[str, Any]] = [spec.to_openai_schema() for spec in TOOL_SPECS.values()]


def execute_tool(name: str, raw_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Validate and execute a registered tool, returning (validated_args, output, status).

    Status is one of: 'ok', 'validation_error', 'unknown_tool', 'error'.
    """
    spec = TOOL_SPECS.get(name)
    if spec is None:
        return (
            raw_args,
            {"error": f"Unknown tool '{name}'. Available tools: {list(TOOL_SPECS.keys())}"},
            "unknown_tool",
        )
    try:
        validated_args, output = spec.validate_and_call(raw_args)
        return validated_args, output, "ok"
    except ValidationError as exc:
        return (
            raw_args,
            {"error": "Argument validation failed", "details": exc.errors()},
            "validation_error",
        )
    except Exception as exc:
        return raw_args, {"error": f"{type(exc).__name__}: {exc}"}, "error"
