"""Glass-Box Biomedical Target & Trial Research Agent — 100% Local Qwen (MLX) Streamlit UI."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from biomed_agent.agent import (
    LOCAL_QWEN_MODELS,
    AgentResult,
    TraceStep,
    check_local_server_health,
    create_openai_client,
    get_local_base_url,
    get_local_model,
    run_biomed_agent,
)
from biomed_agent.citations import linkify_citations_markdown
from biomed_agent.exporter import export_json_brief, export_markdown_brief
from biomed_agent.rag.retriever import get_default_retriever
from biomed_agent.tools.registry import execute_tool

load_dotenv()

st.set_page_config(
    page_title="Biomedical Target & Trial Research Agent (Local Qwen)",
    page_icon="🧬",
    layout="wide",
)

PRESET_QUERIES = {
    "Neuroscience Showcase — Cenobamate / Nav1.1 (SCN1A) in Focal Epilepsy": (
        "What is the current clinical trial landscape, approved safety profile, and recent literature "
        "for sodium channel modulators (e.g., cenobamate or Nav1.1/SCN1A targets) in drug-resistant "
        "focal epilepsy?"
    ),
    "Oncology — KRAS G12C (Sotorasib) in NSCLC": (
        "Summarize the clinical trial landscape, FDA safety label, and ChEMBL target data for "
        "KRAS G12C inhibitors such as sotorasib in non-small cell lung cancer."
    ),
    "Neuroscience — Lecanemab Safety vs. Alzheimer's Trials": (
        "Compare the FDA boxed warning and safety profile of lecanemab with its ongoing clinical "
        "trials in Alzheimer's disease."
    ),
    "Oncology — Trastuzumab Deruxtecan ILD Risk": (
        "What boxed warnings appear on the FDA label for fam-trastuzumab deruxtecan-nxki (Enhertu), "
        "and what recent PubMed papers discuss its interstitial lung disease risk?"
    ),
    "Neuroscience — LRRK2 Inhibitors in Parkinson's Disease": (
        "What clinical trials and ChEMBL target bioactivity data exist for LRRK2 inhibitors in "
        "Parkinson's disease?"
    ),
}


def _render_trace_step(step: TraceStep) -> None:
    status_emoji = {"ok": "✅", "validation_error": "⚠️", "unknown_tool": "⚠️", "error": "❌"}.get(
        step.status, "ℹ️"
    )
    header = (
        f"{status_emoji} **Step {step.step}** · `{step.tool}` · "
        f"`{step.status}` · {step.latency_ms:.0f} ms"
    )
    with st.expander(header, expanded=False):
        st.caption("Validated Pydantic Arguments")
        st.json(step.validated_args)
        st.caption("Raw Tool Payload")
        st.json(step.output)


def _render_result(result: AgentResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reasoning Steps", result.steps)
    c2.metric("Tool Calls", len(result.trace))
    grounding_pct = f"{result.citations.grounding_rate * 100:.0f}%"
    c3.metric(
        "Citation Grounding",
        grounding_pct,
        delta=(
            f"{len(result.citations.grounded_citations)}/{result.citations.total_citations} verified"
            if result.citations.total_citations > 0
            else "No IDs cited"
        ),
        delta_color="normal" if not result.citations.ungrounded_citations else "inverse",
    )
    c4.metric("Total Latency", f"{result.total_latency_ms / 1000:.2f}s")

    if result.citations.ungrounded_citations:
        st.error(
            "Ungrounded citations flagged (not found verbatim in tool outputs): "
            + ", ".join(f"`{c}`" for c in result.citations.ungrounded_citations)
        )
    elif result.citations.total_citations > 0:
        st.success(
            f"100% Citation Grounding Verified — all {result.citations.total_citations} cited "
            "primary identifiers match verbatim tool outputs from this run."
        )

    st.subheader("Research Synthesis")
    st.markdown(linkify_citations_markdown(result.answer))

    if result.citations.grounded_citations:
        with st.expander(
            f"Verified Primary Citations ({len(result.citations.grounded_citations)})", expanded=True
        ):
            for cid in result.citations.grounded_citations:
                if cid.startswith("NCT"):
                    st.markdown(f"- [{cid}](https://clinicaltrials.gov/study/{cid}) — ClinicalTrials.gov")
                elif cid.startswith("PMID:"):
                    num = cid.split(":", 1)[1]
                    st.markdown(f"- [{cid}](https://pubmed.ncbi.nlm.nih.gov/{num}/) — PubMed")
                elif cid.startswith("CHEMBL"):
                    st.markdown(
                        f"- [{cid}](https://www.ebi.ac.uk/chembl/g/#search_results/all/query={cid}) — EBI ChEMBL"
                    )

    st.subheader("Export Brief")
    col_md, col_json = st.columns(2)
    with col_md:
        st.download_button(
            label="Download Markdown Brief (.md)",
            data=export_markdown_brief(result),
            file_name="biomed_research_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with col_json:
        st.download_button(
            label="Download Full JSON Trace (.json)",
            data=export_json_brief(result),
            file_name="biomed_research_trace.json",
            mime="application/json",
            use_container_width=True,
        )


# --- Sidebar: 100% Local Qwen (MLX) Configuration ---

with st.sidebar:
    st.title("🖥️ Local Qwen (MLX)")
    st.caption("Runs 100% locally on Apple Silicon — zero frontier APIs or keys required.")

    base_url = st.text_input(
        "Local MLX Server URL",
        value=get_local_base_url(),
        help="OpenAI-compatible endpoint served by `mlx_lm.server`.",
    )

    server_ok, loaded_models, health_msg = check_local_server_health(base_url)
    if server_ok:
        st.success(f"Online · {health_msg}")
    else:
        st.warning(
            f"{health_msg}\n\nStart it in a terminal:\n```bash\n./scripts/start_local_qwen.sh\n```"
        )

    default_model = get_local_model()
    model_options = list(dict.fromkeys([*loaded_models, *LOCAL_QWEN_MODELS]))
    default_idx = model_options.index(default_model) if default_model in model_options else 0

    model = st.selectbox(
        "Local Qwen Model",
        options=model_options,
        index=default_idx,
        help="Models cached locally in ~/.cache/huggingface/hub and served by mlx_lm.server.",
    )
    max_steps = st.slider("Max Reasoning Steps", min_value=2, max_value=10, value=6)

    st.divider()
    st.markdown("**Wired Biomedical Tools (No Keys Required)**")
    st.markdown(
        "- `search_clinical_trials` (ClinicalTrials.gov v2)\n"
        "- `search_pubmed` (NCBI E-utilities)\n"
        "- `get_drug_safety_label` (OpenFDA Drug API)\n"
        "- `search_chembl_target` (EBI ChEMBL REST)\n"
        "- `search_biomed_knowledge_base` (Hybrid Vector DB + BM25 RRF)"
    )

# --- Main Page ---

st.title("🧬 Biomedical Target & Trial Research Agent")
st.caption(
    "Zero-framework Python tool-calling agent · 100% Local Qwen (MLX) · "
    "Hybrid Vector DB + BM25 RAG · Strict Pydantic validation · Verbatim NCT / PMID / ChEMBL citation grounding"
)

tab_agent, tab_rag, tab_sandbox = st.tabs(
    [
        "🤖 Local Qwen Research Agent",
        "📚 Hybrid RAG & Vector DB",
        "🔬 Live Biomedical API Sandbox",
    ]
)

with tab_agent:
    selected_preset = st.selectbox(
        "Choose a preset neuroscience / oncology query or write your own below:",
        options=list(PRESET_QUERIES.keys()),
    )
    question = st.text_area(
        "Research Question",
        value=PRESET_QUERIES[selected_preset],
        height=100,
    )

    run_clicked = st.button("Run Local Qwen Agent", type="primary")

    if run_clicked:
        if not question.strip():
            st.warning("Please enter a research question.")
        elif not server_ok:
            st.error(
                f"Local Qwen MLX server is not running at `{base_url}`. "
                "Start it with `./scripts/start_local_qwen.sh` and click **Run Local Qwen Agent** again."
            )
        else:
            client = create_openai_client(base_url=base_url.strip())

            st.subheader("Live Execution Trace")
            trace_container = st.container()

            def _on_step(step: TraceStep) -> None:
                with trace_container:
                    _render_trace_step(step)

            with st.status(f"Running local `{model}` tool-calling loop...", expanded=True) as status_box:
                try:
                    result = run_biomed_agent(
                        question=question.strip(),
                        client=client,
                        model=model.strip(),
                        max_steps=max_steps,
                        on_step=_on_step,
                    )
                    st.session_state["last_result"] = result
                    status_box.update(
                        label=(
                            f"Completed on {model} in {result.steps} steps "
                            f"({len(result.trace)} tool calls, {result.total_latency_ms / 1000:.2f}s)"
                        ),
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    status_box.update(label=f"Agent run failed: {exc}", state="error")
                    st.exception(exc)

    if "last_result" in st.session_state:
        saved: AgentResult = st.session_state["last_result"]
        if not run_clicked:
            st.subheader("Execution Trace")
            for step in saved.trace:
                _render_trace_step(step)
        st.divider()
        _render_result(saved)

with tab_rag:
    retriever = get_default_retriever()
    stats = retriever.stats()
    st.markdown(
        "Inspect and query the local **SQLite + NumPy Vector Database** combining "
        "L2-normalized dense embeddings, **Okapi BM25**, **Reciprocal Rank Fusion (RRF)**, "
        "and cross-feature reranking."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexed Documents", stats["total_documents"])
    m2.metric("Indexed Chunks", stats["total_chunks"])
    m3.metric("Vector Dimension", f"{stats['embedding_dim']}d")
    m4.metric("Fusion Engine", "Hybrid RRF")

    rc1, rc2, rc3, rc4 = st.columns([4, 1.5, 1.5, 1])
    rag_query = rc1.text_input(
        "Semantic / Hybrid Query",
        value="cenobamate slow titration protocol to prevent DRESS and QT shortening",
    )
    rag_mode = rc2.selectbox("Retrieval Mode", ["hybrid", "vector", "bm25"], index=0)
    rag_domain = rc3.selectbox("Domain Filter", ["all", "neuroscience", "oncology"], index=0)
    rag_k = int(rc4.number_input("Top K", min_value=1, max_value=10, value=4))

    if st.button("Search Vector DB", type="primary"):
        t0 = time.perf_counter()
        hits = retriever.retrieve(
            query=rag_query,
            top_k=rag_k,
            domain="" if rag_domain == "all" else rag_domain,
            mode=rag_mode,  # type: ignore[arg-type]
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st.caption(
            f"Retrieved {len(hits)} chunks in **{elapsed_ms:.2f} ms** · "
            f"Model: `{stats['embedding_model']}` · Mode: `{rag_mode}`"
        )
        for rank, hit in enumerate(hits, start=1):
            with st.expander(
                f"#{rank} · {hit.chunk.title} (`{hit.chunk.citation_id}`) · "
                f"Rerank `{hit.rerank_score:.3f}` | Cosine `{hit.dense_score:.3f}` | "
                f"BM25 `{hit.bm25_score:.2f}` | RRF `{hit.rrf_score:.4f}`",
                expanded=(rank <= 2),
            ):
                st.markdown(linkify_citations_markdown(hit.chunk.text))
                st.caption(
                    f"Chunk `{hit.chunk.chunk_id}` · Domain: `{hit.chunk.domain}` · "
                    f"Source: `{hit.chunk.source_type}` · Metadata: `{hit.chunk.metadata}`"
                )

    with st.expander("➕ Ingest Custom Biomedical Document into Local Vector DB", expanded=False):
        ic1, ic2, ic3 = st.columns([2, 1, 1])
        new_title = ic1.text_input("Document Title", value="Custom Preclinical Note")
        new_domain = ic2.selectbox("Domain", ["neuroscience", "oncology"], key="ingest_domain")
        new_cid = ic3.text_input("Citation ID", value="PMID:38000001")
        new_text = st.text_area(
            "Document Text (auto-chunked with sentence overlap & persisted to SQLite)",
            height=90,
            placeholder="Paste an abstract, clinical guideline excerpt, or assay note...",
        )
        if st.button("Chunk, Embed & Upsert"):
            if not new_text.strip():
                st.warning("Enter document text to ingest.")
            else:
                doc_id = f"custom_{int(time.time())}"
                added = retriever.ingest_text(
                    doc_id=doc_id,
                    title=new_title.strip() or "Custom Biomedical Note",
                    text=new_text.strip(),
                    domain=new_domain,
                    citation_id=new_cid.strip() or "KB-CUSTOM",
                )
                st.success(f"Indexed {added} chunk(s) into `{stats['db_path']}` (total: {retriever.store.count()}).")

with tab_sandbox:
    st.markdown(
        "Test all five biomedical tools directly through the same Pydantic-validated "
        "`execute_tool()` layer used by the agent."
    )
    tool_choice = st.selectbox(
        "Select Biomedical Tool",
        [
            "search_clinical_trials",
            "search_pubmed",
            "get_drug_safety_label",
            "search_chembl_target",
            "search_biomed_knowledge_base",
        ],
    )

    raw_args: dict[str, Any] = {}
    if tool_choice == "search_clinical_trials":
        c1, c2, c3 = st.columns([2, 2, 1])
        raw_args["condition"] = c1.text_input("Condition", value="focal epilepsy")
        raw_args["intervention"] = c2.text_input("Intervention (optional)", value="cenobamate")
        raw_args["limit"] = int(c3.number_input("Limit", min_value=1, max_value=20, value=5))
    elif tool_choice == "search_pubmed":
        c1, c2 = st.columns([3, 1])
        raw_args["query"] = c1.text_input("PubMed Query", value="cenobamate focal epilepsy")
        raw_args["limit"] = int(c2.number_input("Limit", min_value=1, max_value=15, value=5))
    elif tool_choice == "get_drug_safety_label":
        c1, c2 = st.columns([3, 1])
        raw_args["drug_name"] = c1.text_input("Drug Name (Brand or Generic)", value="cenobamate")
        raw_args["limit"] = int(c2.number_input("Limit", min_value=1, max_value=5, value=2))
    elif tool_choice == "search_chembl_target":
        c1, c2, c3 = st.columns([2, 2, 1])
        raw_args["query"] = c1.text_input("Target Gene / Protein", value="SCN1A")
        raw_args["organism"] = c2.text_input("Organism", value="Homo sapiens")
        raw_args["limit"] = int(c3.number_input("Limit", min_value=1, max_value=10, value=5))
    elif tool_choice == "search_biomed_knowledge_base":
        c1, c2, c3 = st.columns([3, 1.5, 1])
        raw_args["query"] = c1.text_input("RAG Query", value="cenobamate DRESS titration schedule")
        raw_args["retrieval_mode"] = c2.selectbox("Mode", ["hybrid", "vector", "bm25"])
        raw_args["top_k"] = int(c3.number_input("Top K", min_value=1, max_value=10, value=4))

    if st.button("Execute Tool", type="primary"):
        t0 = time.perf_counter()
        validated, output, status = execute_tool(tool_choice, raw_args)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st.info(f"Status: `{status}` · Latency: `{elapsed_ms:.0f} ms` · Validated Args: `{validated}`")
        st.json(output)
