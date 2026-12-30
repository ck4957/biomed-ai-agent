# Biomedical Target & Trial Research Agent

> **Zero-framework Python agentic AI system** combining **100% local Qwen3-4B (Apple Silicon MLX) tool calling**, a persistent **Hybrid RAG Vector Database (256d Cosine + Okapi BM25 + RRF + Reranking)**, strict **Pydantic v2 schema validation**, **100% verbatim citation grounding verification**, a **`pytest` reliability evaluation harness**, a glass-box **Streamlit UI**, and an **interactive GitHub Pages portfolio sandbox**.
>
> **Live Interactive Demo:** https://ck4957.github.io/biomed-ai-agent/  
> **Zero frontier API keys or credentials required.**

![Biomedical AI Agent End-to-End Demo](assets/biomed-agent-demo.gif)

---

## Key AI Engineering Capabilities Highlighted

| Capability | Implementation in This Repo |
| --- | --- |
| **Native LLM Function Calling** | From-scratch OpenAI-compatible tool-calling loop ([agent.py](src/biomed_agent/agent.py)) with fallback `<tool_call>` XML parsing for compact local models. |
| **100% Local LLM Inference** | Single-threaded Apple Silicon Metal server ([local_server.py](src/biomed_agent/local_server.py)) running quantized `mlx-community/Qwen3-4B-Instruct-2507-4bit`. |
| **Hybrid RAG & Persistent Vector DB** | From-scratch SQLite + NumPy 256d L2-normalized vector store ([vector_store.py](src/biomed_agent/rag/vector_store.py)), sentence-overlap chunking ([chunker.py](src/biomed_agent/rag/chunker.py)), 32-axis biomedical concept + n-gram dense embeddings ([embeddings.py](src/biomed_agent/rag/embeddings.py)), Okapi BM25, Reciprocal Rank Fusion (`k=60`), and cross-feature reranking ([retriever.py](src/biomed_agent/rag/retriever.py)). |
| **Strict Pydantic v2 Tool Gate** | Typed schemas & bounds validation ([registry.py](src/biomed_agent/tools/registry.py)) across 5 tools (ClinicalTrials.gov v2, NCBI PubMed, OpenFDA, EBI ChEMBL, and Hybrid Vector RAG) with exponential-backoff HTTP retries ([http_client.py](src/biomed_agent/http_client.py)). |
| **Anti-Hallucination Citation Audit** | Deterministic verifier ([citations.py](src/biomed_agent/citations.py)) ensuring 100% of cited `NCT########`, `PMID:########`, and `CHEMBL######` IDs appear verbatim in tool outputs. |
| **Automated Reliability & RAG Evals** | `pytest` evaluation harness ([evals/](evals/)) measuring Tool Precision/Recall/F1, Verbatim Citation Grounding, 3× Trajectory Consistency (Jaccard), and RAG Recall@k / MRR@3 ablations. |
| **Interactive GitHub Pages Demo** | Zero-backend static portfolio site ([docs/](docs/)) with a client-side mock server replaying authentic captured traces + a **live in-browser 256d Cosine + BM25 + RRF Vector Search Playground**. |

---

## System Architecture

```mermaid
flowchart LR
    U["Research Question"] --> A["From-Scratch Agent Loop<br/>(agent.py)"]
    A <--> LLM["Local Qwen3-4B MLX Server<br/>(127.0.0.1:8090/v1)"]
    A --> V["Pydantic v2 Tool Router<br/>(registry.py)"]
    V --> T1["ClinicalTrials.gov v2<br/>(NCT IDs)"]
    V --> T2["NCBI PubMed E-utilities<br/>(PMIDs + Abstracts)"]
    V --> T3["OpenFDA Drug Labels<br/>(Boxed Warnings / MoA)"]
    V --> T4["EBI ChEMBL REST<br/>(Targets + IC50/Ki)"]
    V --> T5["Hybrid RAG Vector DB<br/>(SQLite + NumPy 256d + BM25 RRF)"]
    T1 & T2 & T3 & T4 & T5 --> C["Verbatim Citation Auditor<br/>(citations.py)"]
    C --> UI["Glass-Box Streamlit UI &<br/>Markdown/JSON Brief Exporter"]
    C --> EV["pytest Reliability &<br/>RAG Eval Harness"]
```

---

## Interactive GitHub Pages Demo (No Setup Required)

The [`docs/`](docs/) directory ships a self-contained static web app designed for **GitHub Pages** (`Settings → Pages → Source: main / docs`):

- **Interactive Agent Console (Mock Server):** Replay all 5 real captured neuroscience & oncology runs step-by-step (Pydantic-validated arguments, raw tool JSON payloads, 100% citation verification, `.md` / `.json` export) or ask custom questions powered by live in-browser RAG.
- **Live Hybrid RAG & Vector DB Playground:** Runs real 256-dim dense cosine similarity + Okapi BM25 + RRF fusion directly in the browser, displays activated biomedical semantic concept axes, and supports live custom document ingestion.
- **Reliability & RAG Eval Dashboard:** Interactive breakdown of citation grounding, tool F1, and retrieval ablation metrics.

---

## Showcase Question

> *"What is the current clinical trial landscape, approved safety profile, slow titration protocol for DRESS mitigation, and recent literature for sodium channel modulators (cenobamate and Nav1.1/SCN1A targets) in drug-resistant focal epilepsy?"*

---

## Local Setup (100% Local on Apple Silicon — Zero API Keys)

```bash
# 1. Create virtual environment & install package
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Start the local Qwen3-4B MLX server (http://127.0.0.1:8090/v1)
./scripts/start_local_qwen.sh

# 3. In a second terminal, launch the glass-box Streamlit UI
source .venv/bin/activate
streamlit run app.py
```

Copy `.env.example` to `.env` if you wish to customize `BIOMED_BASE_URL`, `BIOMED_MODEL`, or optionally point `BIOMED_EMBEDDING_BASE_URL` / `BIOMED_EMBEDDING_MODEL` at an OpenAI-compatible embedding server.

---

## Reliability & RAG Evaluation Suite

```bash
source .venv/bin/activate

# Fast offline unit + Hybrid RAG + Vector DB + dataset integrity tests (21 tests)
pytest evals/test_tools_unit.py evals/test_rag_unit.py evals/test_agent_evals.py -m "not live_llm"

# Live integration tests against ClinicalTrials.gov, PubMed, OpenFDA, and ChEMBL
pytest evals/test_live_apis.py -m live_api

# End-to-end reliability & 3x trajectory consistency evals against local Qwen MLX server
pytest evals/test_agent_evals.py -m live_llm

# Generate a full Markdown + JSON eval report table on local Qwen
python -m evals.run_eval_report --limit 6 --consistency-runs 3
```

### Verified Local Benchmark Snapshot (`mlx-community/Qwen3-4B-Instruct-2507-4bit`)

| Metric | Score |
| --- | --- |
| Offline Unit + Hybrid RAG + Integrity Tests | **21 / 21 PASS** |
| Verbatim Citation Grounding Rate | **100.0%** (0 hallucinated IDs) |
| Tool Selection Precision / Recall / F1 | **100.0% / 100.0% / 100.0%** |
| Hybrid RAG Retrieval (Recall@1 / Recall@3 / MRR@3) | **100% / 100% / 1.00** |

---

## Project Structure

```text
├── app.py                              # Glass-box Streamlit UI (Agent + Hybrid RAG + API Sandbox)
├── assets/biomed-agent-demo.gif        # Animated end-to-end demo GIF
├── docs/                               # Static GitHub Pages interactive portfolio & mock server
│   ├── index.html                      # 4-tab portfolio app (Agent, Live Vector DB, Evals, Architecture)
│   ├── app.js                          # Client-side Mock Server + Live In-Browser Hybrid RAG Engine
│   ├── styles.css                      # Responsive dark glass-box UI theme
│   └── data/                           # Exported 256d vector index, RAG benchmarks & captured traces
├── src/biomed_agent/
│   ├── agent.py                        # From-scratch native tool-calling loop + trace capture
│   ├── local_server.py                 # Apple Silicon MLX OpenAI-compatible HTTP server
│   ├── citations.py                    # Verbatim NCT / PMID / ChEMBL grounding auditor + linkifier
│   ├── exporter.py                     # Markdown & JSON brief exporters
│   ├── http_client.py                  # Resilient HTTP client with bounded exponential backoff
│   ├── rag/                            # Hybrid RAG & persistent local Vector Database
│   │   ├── chunker.py                  # Sentence-aligned overlapping chunker
│   │   ├── corpus.py                   # Curated neuroscience & oncology reference corpus
│   │   ├── embeddings.py               # 256d biomedical dense embedder + OpenAI-compat adapter
│   │   ├── vector_store.py             # Persistent SQLite + NumPy L2-normalized vector store
│   │   └── retriever.py                # Okapi BM25 + Dense Cosine + RRF + Cross-Feature Reranker
│   └── tools/                          # Pydantic-validated biomedical tools
│       ├── clinical_trials.py          # ClinicalTrials.gov API v2
│       ├── pubmed.py                   # NCBI PubMed E-utilities
│       ├── openfda.py                  # OpenFDA Drug Labeling API
│       ├── chembl.py                   # EBI ChEMBL REST API
│       ├── rag_kb.py                   # Hybrid Vector DB RAG tool
│       └── registry.py                 # Strict Pydantic v2 schemas & OpenAI tool definitions
├── evals/                              # pytest unit, RAG, live API, and golden dataset eval harness
└── scripts/                            # Local MLX launcher, portfolio data exporter & GIF builder
```
