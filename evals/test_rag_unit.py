"""Unit tests and retrieval benchmarks for the Hybrid RAG & SQLite Vector DB layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from biomed_agent.rag.chunker import chunk_document
from biomed_agent.rag.corpus import DEFAULT_BIOMED_DOCUMENTS
from biomed_agent.rag.embeddings import LocalBiomedEmbedder
from biomed_agent.rag.retriever import HybridRetriever
from biomed_agent.rag.vector_store import SQLiteVectorStore
from biomed_agent.tools.registry import execute_tool

RAG_BENCHMARK_CASES = [
    ("Xcopri rapid dose escalation eosinophilia rash safety", "kb_neuro_cenobamate_titration_dress", "neuroscience"),
    ("persistent sodium current GABAA positive allosteric modulator focal seizures", "kb_neuro_cenobamate_moa", "neuroscience"),
    ("Nav1.1 inhibitory interneuron haploinsufficiency Dravet TANGO ASO", "kb_neuro_scn1a_nav11_dravet", "neuroscience"),
    ("Leqembi ApoE4 homozygote MRI edema microhemorrhage boxed warning", "kb_neuro_lecanemab_aria", "neuroscience"),
    ("Parkinson Rab10 Thr73 kinase inhibitor BIIB122 lysosomal", "kb_neuro_lrrk2_parkinsons", "neuroscience"),
    ("Lumakras covalent switch-II pocket GDP-bound NSCLC resistance MET", "kb_onco_kras_g12c_sotorasib", "oncology"),
    ("Enhertu topoisomerase payload bystander Grade 1 pneumonitis corticosteroids", "kb_onco_tdxd_ild_protocol", "oncology"),
    ("Tagrisso T790M gatekeeper C797S acquired resistance FLAURA", "kb_onco_osimertinib_egfr", "oncology"),
    ("BCL-2 apoptosis hyperkalemia 5-week ramp-up schedule CLL", "kb_onco_venetoclax_tls", "oncology"),
]


def test_chunker_preserves_sentences_and_identifiers() -> None:
    text = (
        "Trial NCT01866111 enrolled drug-resistant focal epilepsy patients. "
        "Study PMID:31732450 demonstrated 21% seizure freedom at 400 mg/day. "
        "Target CHEMBL1845 encodes human Nav1.1 alpha subunit. "
        "Slow titration eliminated DRESS in NCT02535091."
    )
    chunks = chunk_document(
        doc_id="test_doc",
        title="Test",
        text=text,
        domain="neuroscience",
        source_type="clinical_review",
        citation_id="PMID:31732450",
        max_chars=160,
        overlap_sentences=1,
    )
    assert len(chunks) >= 2
    joined = " ".join(c.text for c in chunks)
    for token in ("NCT01866111", "PMID:31732450", "CHEMBL1845", "NCT02535091"):
        assert token in joined


def test_local_embedder_l2_normalized_and_semantic_bridge() -> None:
    embedder = LocalBiomedEmbedder(dim=256)
    vecs = embedder.embed([
        "Nav1.1 inhibitory interneurons in Dravet syndrome",
        "SCN1A voltage-gated sodium channel epileptic encephalopathy",
        "Venetoclax BCL-2 tumor lysis syndrome in leukemia",
    ])
    assert vecs.shape == (3, 256)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    sim_related = float(vecs[0] @ vecs[1])
    sim_unrelated = float(vecs[0] @ vecs[2])
    assert sim_related > sim_unrelated + 0.15


def test_sqlite_vector_store_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "test_vectors.sqlite"
    embedder = LocalBiomedEmbedder(dim=256)

    store1 = SQLiteVectorStore(db_file, dim=256)
    retriever1 = HybridRetriever(store=store1, embedder=embedder)
    added = retriever1.ingest_documents(DEFAULT_BIOMED_DOCUMENTS)
    assert added >= len(DEFAULT_BIOMED_DOCUMENTS)
    store1.close()

    # Reopen from disk and verify vectors + metadata survived intact
    store2 = SQLiteVectorStore(db_file, dim=256)
    assert store2.count() == added
    q_vec = embedder.embed(["cenobamate DRESS titration"])[0]
    results = store2.search_vector(q_vec, top_k=3)
    assert len(results) == 3
    assert results[0][0].doc_id == "kb_neuro_cenobamate_titration_dress"
    store2.close()


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_rag_retrieval_modes_and_benchmark(mode: str) -> None:
    retriever = HybridRetriever()
    retriever.ingest_documents(DEFAULT_BIOMED_DOCUMENTS)

    hits_at_1 = 0
    hits_at_3 = 0
    mrr_sum = 0.0

    for query, expected_doc_id, _ in RAG_BENCHMARK_CASES:
        hits = retriever.retrieve(query, top_k=3, mode=mode)  # type: ignore[arg-type]
        doc_ids = [h.chunk.doc_id for h in hits]
        if expected_doc_id in doc_ids:
            hits_at_3 += 1
            rank = doc_ids.index(expected_doc_id) + 1
            mrr_sum += 1.0 / rank
            if rank == 1:
                hits_at_1 += 1

    recall_at_3 = hits_at_3 / len(RAG_BENCHMARK_CASES)
    mrr = mrr_sum / len(RAG_BENCHMARK_CASES)
    assert recall_at_3 >= 0.85, f"{mode} Recall@3 too low: {recall_at_3:.2f}"
    if mode == "hybrid":
        assert hits_at_1 / len(RAG_BENCHMARK_CASES) >= 0.85
        assert mrr >= 0.90


def test_dynamic_ingestion_and_domain_filter() -> None:
    retriever = HybridRetriever()
    retriever.ingest_documents(DEFAULT_BIOMED_DOCUMENTS)
    added = retriever.ingest_text(
        doc_id="custom_biotech_note",
        title="Novel Nav1.8 Selective Inhibitor Suzetrigine in Acute Pain",
        text="Suzetrigine (VX-548) selectively blocks peripheral Nav1.8 sodium channels without CNS addiction risk.",
        domain="neuroscience",
        citation_id="NCT05558410",
    )
    assert added == 1

    neuro_hits = retriever.retrieve("VX-548 Nav1.8 acute pain", top_k=3, domain="neuroscience")
    assert neuro_hits[0].chunk.doc_id == "custom_biotech_note"
    assert all(h.chunk.domain == "neuroscience" for h in neuro_hits)

    onco_hits = retriever.retrieve("VX-548 Nav1.8 acute pain", top_k=3, domain="oncology")
    assert all(h.chunk.domain == "oncology" for h in onco_hits)


def test_rag_tool_pydantic_validation() -> None:
    validated, output, status = execute_tool(
        "search_biomed_knowledge_base",
        {"query": "cenobamate titration DRESS", "top_k": 3, "retrieval_mode": "hybrid"},
    )
    assert status == "ok"
    assert validated["top_k"] == 3
    assert output["returned_count"] == 3
    assert "scores" in output["chunks"][0]

    _, bad_out, bad_status = execute_tool(
        "search_biomed_knowledge_base",
        {"query": "x", "top_k": 99, "retrieval_mode": "invalid_mode"},
    )
    assert bad_status == "validation_error"
    assert "details" in bad_out
