"""From-scratch biomedical research agent loop wired for local Qwen (MLX OpenAI-compatible server)."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable

import httpx
from openai import OpenAI

from biomed_agent.citations import CitationReport, verify_citations
from biomed_agent.tools.registry import TOOL_SCHEMAS, execute_tool

DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8090/v1"
DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_LOCAL_API_KEY = "local-mlx"

LOCAL_QWEN_MODELS = [
    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "unsloth/Qwen4-35B-A3B-MLX-4bit",
]

THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = """You are a rigorous biomedical discovery research assistant specializing in neuroscience and oncology.

Operating rules:
1. Tool selection: Only call tools that are genuinely relevant to the user's question.
   - Use `search_clinical_trials` for clinical studies, NCT IDs, trial phases, sponsors, and endpoints.
   - Use `search_pubmed` for peer-reviewed literature, recent publications, preclinical/clinical evidence, and PMIDs.
   - Use `get_drug_safety_label` for FDA-approved indications, boxed warnings, contraindications, mechanism of action, and adverse events.
   - Use `search_chembl_target` for molecular targets (e.g., SCN1A, Nav1.1, EGFR, KRAS), small-molecule mechanisms, and IC50/Ki/EC50 bioactivity data.
   - Use `search_biomed_knowledge_base` (Hybrid Vector DB + BM25 RAG) for deep clinical protocols (e.g., titration schedules, ARIA/ILD/TLS monitoring), mechanism-of-action context, and acquired resistance biology grounded in curated reference chunks.
2. Strict citation grounding: Every factual claim about a trial, paper, or compound/target MUST cite the exact identifier returned in the tool outputs using these formats:
   - Clinical trials: `NCT########` (e.g., `NCT01866111`)
   - PubMed papers: `PMID:########` (e.g., `PMID:31732450`)
   - ChEMBL targets/molecules: `CHEMBL######` (e.g., `CHEMBL1955`)
   - FDA labels: cite the drug name and FDA label section (e.g., Boxed Warning, Warnings and Precautions).
3. Zero fabrication: Never invent, guess, or recall NCT IDs, PMIDs, ChEMBL IDs, or bioactivity numbers from memory. If a tool returns no records or an error, state that explicitly.
4. Structure your final brief clearly with headings matching the user's question (e.g., Clinical Trial Landscape, Approved Safety Profile, Target & Bioactivity Data, Recent Literature, and Key Takeaways)."""


@dataclass
class TraceStep:
    step: int
    tool: str
    raw_args: dict[str, Any]
    validated_args: dict[str, Any]
    status: str  # 'ok' | 'validation_error' | 'unknown_tool' | 'error'
    latency_ms: float
    output: dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tool": self.tool,
            "raw_args": self.raw_args,
            "validated_args": self.validated_args,
            "status": self.status,
            "latency_ms": round(self.latency_ms, 1),
            "output": self.output,
            "timestamp": self.timestamp,
        }


@dataclass
class AgentResult:
    question: str
    answer: str
    model: str
    trace: list[TraceStep] = field(default_factory=list)
    steps: int = 0
    total_latency_ms: float = 0.0
    citations: CitationReport = field(default_factory=CitationReport)
    reached_max_steps: bool = False

    @property
    def tools_called(self) -> list[str]:
        return [t.tool for t in self.trace]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "model": self.model,
            "steps": self.steps,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "reached_max_steps": self.reached_max_steps,
            "tools_called": self.tools_called,
            "citations": self.citations.to_dict(),
            "answer": self.answer,
            "trace": [t.to_dict() for t in self.trace],
        }


def get_local_base_url(base_url: str | None = None) -> str:
    return (
        base_url
        or os.getenv("BIOMED_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or DEFAULT_LOCAL_BASE_URL
    ).rstrip("/")


def get_local_model(model: str | None = None) -> str:
    return model or os.getenv("BIOMED_MODEL") or DEFAULT_LOCAL_MODEL


def check_local_server_health(base_url: str | None = None, timeout: float = 2.0) -> tuple[bool, list[str], str]:
    """Check whether the local MLX OpenAI-compatible server is reachable and list loaded models."""
    url = get_local_base_url(base_url)
    try:
        resp = httpx.get(f"{url}/models", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
        return True, models, f"Connected to {url}"
    except Exception as exc:
        return False, [], f"Local Qwen server not reachable at {url} ({type(exc).__name__})"


def create_openai_client(
    api_key: str | None = None,
    base_url: str | None = None,
) -> OpenAI:
    """Create an OpenAI-compatible client pointed at the local Qwen MLX server."""
    resolved_base_url = get_local_base_url(base_url)
    resolved_key = api_key or os.getenv("OPENAI_API_KEY") or DEFAULT_LOCAL_API_KEY
    return OpenAI(api_key=resolved_key, base_url=resolved_base_url, timeout=180.0)


def _strip_thinking_tags(text: str) -> str:
    """Remove optional <think>...</think> reasoning blocks emitted by local Qwen models."""
    return THINK_TAG_RE.sub("", text).strip()


def _parse_fallback_xml_tool_calls(content: str) -> list[Any]:
    """Fallback parser if a local Qwen model emits <tool_call>{...}</tool_call> in message content."""
    parsed: list[Any] = []
    for match in XML_TOOL_CALL_RE.findall(content or ""):
        try:
            obj = json.loads(match)
            name = obj.get("name")
            arguments = obj.get("arguments", {})
            if isinstance(name, str):
                args_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
                parsed.append(
                    SimpleNamespace(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        type="function",
                        function=SimpleNamespace(name=name, arguments=args_str),
                    )
                )
        except Exception:
            continue
    return parsed


def run_biomed_agent(
    question: str,
    client: Any,
    model: str | None = None,
    max_steps: int = 6,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    on_step: Callable[[TraceStep], None] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> AgentResult:
    """Execute the explicit from-scratch tool-calling loop with trace capture and citation verification."""
    resolved_model = get_local_model(model)
    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    trace: list[TraceStep] = []
    step = 0

    while step < max_steps:
        step += 1
        response = client.chat.completions.create(
            model=resolved_model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        msg = response.choices[0].message
        raw_content = msg.content or ""
        tool_calls = list(msg.tool_calls) if msg.tool_calls else _parse_fallback_xml_tool_calls(raw_content)

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": raw_content}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
        messages.append(assistant_msg)

        if not tool_calls:
            answer = _strip_thinking_tags(raw_content)
            citations = verify_citations(answer, [t.to_dict() for t in trace])
            return AgentResult(
                question=question,
                answer=answer,
                model=resolved_model,
                trace=trace,
                steps=step,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                citations=citations,
                reached_max_steps=False,
            )

        for call in tool_calls:
            fn_name = call.function.name
            call_t0 = time.perf_counter()
            try:
                raw_args = json.loads(call.function.arguments or "{}")
                if not isinstance(raw_args, dict):
                    raise ValueError("Tool arguments must decode to a JSON object.")
            except Exception as exc:
                raw_args = {"_raw": call.function.arguments}
                validated_args = raw_args
                output: dict[str, Any] = {"error": f"Malformed JSON arguments: {exc}"}
                status = "validation_error"
            else:
                validated_args, output, status = execute_tool(fn_name, raw_args)

            latency_ms = (time.perf_counter() - call_t0) * 1000.0
            trace_step = TraceStep(
                step=step,
                tool=fn_name,
                raw_args=raw_args,
                validated_args=validated_args,
                status=status,
                latency_ms=latency_ms,
                output=output,
            )
            trace.append(trace_step)
            if on_step is not None:
                on_step(trace_step)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(output, default=str),
                }
            )

    fallback = "Reached maximum reasoning steps before synthesizing a final answer."
    citations = verify_citations(fallback, [t.to_dict() for t in trace])
    return AgentResult(
        question=question,
        answer=fallback,
        model=resolved_model,
        trace=trace,
        steps=max_steps,
        total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        citations=citations,
        reached_max_steps=True,
    )
