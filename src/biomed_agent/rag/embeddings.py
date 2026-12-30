"""Pluggable dense embedding providers (local zero-dependency biomedical embedder + OpenAI-compatible API).

The default `LocalBiomedEmbedder` projects biomedical text into an L2-normalized 256-dimensional
dense vector space using:
  1. Domain-curated biomedical concept axes (drug classes, targets, pathways, adverse events,
     clinical phases, and disease areas) so semantically related terms (e.g., 'Nav1.1' <-> 'SCN1A',
     'Xcopri' <-> 'cenobamate', 'ARIA' <-> 'amyloid-related imaging abnormalities', 'NSCLC' <->
     'non-small cell lung cancer') map to nearby vectors even with zero lexical overlap.
  2. Multi-scale word + character trigram feature hashing for general semantic & morphological similarity.

This runs in <1ms on CPU with NumPy only, requires zero model downloads or API keys, and can be
mirrored identically in browser JavaScript for the interactive GitHub Pages showcase.
"""

from __future__ import annotations

import hashlib
import os
import re
from abc import ABC, abstractmethod
from typing import Sequence

import httpx
import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-_/.:]*", re.IGNORECASE)

# Domain-aligned semantic concept clusters (32 biomedical concept axes).
# Terms in the same cluster activate the same dense semantic dimensions, enabling dense vector
# search to retrieve synonyms, abbreviations, targets, and mechanisms across vocabulary gaps.
BIOMED_CONCEPT_CLUSTERS: list[tuple[str, tuple[str, ...]]] = [
    ("sodium_channel", ("scn1a", "nav1.1", "nav1.2", "nav1.6", "voltage-gated", "sodium", "channel", "persistent", "inactivation", "depolarization")),
    ("cenobamate", ("cenobamate", "xcopri", "ykp3089", "gaba", "gabaa", "allosteric", "partial-onset", "focal", "seizure", "seizures")),
    ("epilepsy_dravet", ("epilepsy", "epileptic", "drug-resistant", "refractory", "dravet", "anticonvulsant", "asm", "antiseizure", "zorevunersen", "stk-001", "aso", "antisense")),
    ("dress_hypersensitivity", ("dress", "eosinophilia", "hypersensitivity", "titration", "rash", "multi-organ", "organ", "systemic")),
    ("cardiac_qt", ("qt", "qtc", "shortening", "prolongation", "arrhythmia", "familial", "cardiac", "ecg", "ventricular")),
    ("neuro_adverse", ("somnolence", "dizziness", "ataxia", "fatigue", "diplopia", "suicidal", "cns", "neurological", "hepatic", "liver")),
    ("alzheimers_amyloid", ("alzheimer", "alzheimers", "amyloid", "abeta", "protofibrils", "plaque", "lecanemab", "leqembi", "cognition", "dementia", "cdr-sb")),
    ("aria_safety", ("aria", "aria-e", "aria-h", "edema", "hemorrhage", "microhemorrhage", "apoe", "apoe4", "homozygotes", "mri", "boxed", "warning")),
    ("parkinsons_lrrk2", ("parkinson", "parkinsons", "lrrk2", "g2019s", "kinase", "lysosomal", "rab10", "biib122", "dnl151", "neurodegeneration", "dopaminergic")),
    ("migraine_cgrp", ("migraine", "cgrp", "rimegepant", "nurtec", "calcitonin", "headache", "antagonist")),
    ("sma_splicing", ("sma", "spinal", "muscular", "atrophy", "risdiplam", "smn2", "splicing", "motor")),
    ("kras_g12c", ("kras", "g12c", "sotorasib", "lumakras", "adagrasib", "gdp", "covalent", "switch-ii", "gtpase", "mapk", "ras")),
    ("nsclc_lung", ("nsclc", "non-small", "lung", "carcinoma", "adenocarcinoma", "thoracic", "pulmonary")),
    ("egfr_tki", ("egfr", "osimertinib", "tagrisso", "t790m", "c797s", "exon19", "l858r", "tyrosine", "kinase", "tki")),
    ("her2_adc", ("her2", "erbb2", "trastuzumab", "deruxtecan", "enhertu", "t-dxd", "adc", "antibody-drug", "conjugate", "topoisomerase", "payload", "breast")),
    ("ild_pneumonitis", ("ild", "interstitial", "pneumonitis", "pulmonary", "corticosteroids", "dyspnea", "cough", "fibrosis")),
    ("glioblastoma_cart", ("glioblastoma", "gbm", "car-t", "chimeric", "il13ra2", "egfrviii", "intrathecal", "brain", "glioma")),
    ("parp_dna_repair", ("parp", "parp1", "olaparib", "synthetic", "lethality", "brca", "homologous", "recombination", "dna")),
    ("bcl2_venetoclax", ("bcl2", "bcl-2", "venetoclax", "apoptosis", "tumor", "lysis", "tls", "cll", "aml", "leukemia", "ramp-up")),
    ("braf_melanoma", ("braf", "v600e", "mek", "melanoma", "resistance", "acquired", "erk", "reactivation", "pathway")),
    ("clinical_trials", ("trial", "trials", "nct", "phase", "randomized", "double-blind", "placebo", "endpoint", "enrollment", "recruiting", "sponsor", "efficacy")),
    ("fda_regulatory", ("fda", "label", "approved", "indication", "indications", "contraindication", "contraindications", "boxed", "precautions", "adverse", "safety")),
    ("chembl_bioactivity", ("chembl", "ic50", "ki", "ec50", "pchembl", "potency", "nanomolar", "nm", "assay", "bioactivity", "binding", "inhibitor", "modulator")),
    ("literature_evidence", ("pubmed", "pmid", "study", "meta-analysis", "cohort", "preclinical", "in-vivo", "biomarker", "pharmacokinetics", "pk")),
    ("mechanism_pharmacology", ("mechanism", "moa", "receptor", "allosteric", "selectivity", "half-life", "cyp", "cyp2c19", "cyp3a4", "metabolism", "interaction")),
    ("dosing_monitoring", ("dose", "dosing", "titration", "monitoring", "baseline", "schedule", "mg", "protocol", "management", "guideline")),
    ("resistance_escape", ("resistance", "mutation", "mutations", "bypass", "amplification", "escape", "relapse", "secondary", "combination")),
    ("neuroscience_domain", ("neuroscience", "cns", "brain", "neuron", "neuronal", "synaptic", "blood-brain", "bbb", "cortex")),
    ("oncology_domain", ("oncology", "cancer", "tumor", "solid", "metastatic", "survival", "pfs", "orr", "response", "progression")),
    ("safety_toxicity", ("toxicity", "hepatotoxicity", "cytopenia", "neutropenia", "myelosuppression", "grade", "fatal", "discontinue", "risk")),
    ("genetics_genomics", ("gene", "genetic", "mutation", "allele", "haploinsufficiency", "exon", "mrna", "expression", "protein")),
    ("small_molecule_biologic", ("small-molecule", "monoclonal", "antibody", "oligonucleotide", "peptide", "compound", "scaffold", "target")),
]


def tokenize_biomed(text: str) -> list[str]:
    """Lowercase tokenizer preserving biomedical symbols (e.g., nav1.1, g12c, nct01866111)."""
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text or "")]


def _stable_hash(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


class BaseEmbedder(ABC):
    """Abstract dense text embedding interface."""

    dim: int
    model_name: str

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), self.dim)."""


class LocalBiomedEmbedder(BaseEmbedder):
    """Deterministic, zero-download 256-dim dense biomedical embedder (concept axes + hashed n-grams)."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 64:
            raise ValueError("Embedding dimension must be >= 64.")
        self.dim = dim
        self.model_name = f"local-biomed-hybrid-embed-v1-{dim}d"
        self._concept_dim = len(BIOMED_CONCEPT_CLUSTERS)  # 32 dims
        self._hash_dim = dim - self._concept_dim  # 224 dims
        self._term_to_axes: dict[str, list[int]] = {}
        for axis_idx, (_, terms) in enumerate(BIOMED_CONCEPT_CLUSTERS):
            for term in terms:
                self._term_to_axes.setdefault(term, []).append(axis_idx)

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_biomed(text)
        if not tokens:
            return vec

        # 1. Domain concept semantic projection (weighted strongly for semantic recall)
        for tok in tokens:
            axes = self._term_to_axes.get(tok)
            if axes:
                for ax in axes:
                    vec[ax] += 2.2
            else:
                # Prefix / stem match for longer biomedical terms (e.g., 'epileptogenesis', 'neurotoxicity')
                if len(tok) >= 5:
                    for term, term_axes in self._term_to_axes.items():
                        if len(term) >= 5 and (tok.startswith(term[:5]) or term.startswith(tok[:5])):
                            for ax in term_axes:
                                vec[ax] += 1.0

        # 2. Signed feature hashing of unigrams, bigrams, and char trigrams into remaining dims
        offset = self._concept_dim
        hash_dim = self._hash_dim
        for tok in tokens:
            h = _stable_hash(f"w:{tok}")
            bucket = offset + (h % hash_dim)
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            # Boost exact biomedical identifiers and gene symbols
            weight = 1.8 if (tok.startswith(("nct", "pmid", "chembl")) or any(c.isdigit() for c in tok)) else 1.0
            vec[bucket] += sign * weight

            if len(tok) >= 4:
                padded = f"^{tok}$"
                for i in range(len(padded) - 2):
                    tri = padded[i : i + 3]
                    th = _stable_hash(f"c:{tri}")
                    tb = offset + (th % hash_dim)
                    ts = 1.0 if ((th >> 16) & 1) == 0 else -1.0
                    vec[tb] += ts * 0.28

        for i in range(len(tokens) - 1):
            bg = f"b:{tokens[i]}_{tokens[i + 1]}"
            bh = _stable_hash(bg)
            bb = offset + (bh % hash_dim)
            bs = 1.0 if ((bh >> 16) & 1) == 0 else -1.0
            vec[bb] += bs * 0.75

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack([self._embed_single(t) for t in texts]).astype(np.float32)
        return matrix


class OpenAICompatEmbedder(BaseEmbedder):
    """Optional OpenAI-compatible `/v1/embeddings` client (for local Ollama/vLLM/OpenAI servers)."""

    def __init__(self, base_url: str, model: str, api_key: str = "local-mlx", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.api_key = api_key
        self.timeout = timeout
        self.dim = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 256), dtype=np.float32)
        resp = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model_name, "input": list(texts)},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        mat = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        mat = mat / norms
        self.dim = mat.shape[1]
        return mat


def create_embedder() -> BaseEmbedder:
    """Factory that uses an external OpenAI-compatible embedding endpoint if configured, else local."""
    embed_url = os.getenv("BIOMED_EMBEDDING_BASE_URL", "").strip()
    embed_model = os.getenv("BIOMED_EMBEDDING_MODEL", "").strip()
    if embed_url and embed_model:
        return OpenAICompatEmbedder(
            base_url=embed_url,
            model=embed_model,
            api_key=os.getenv("OPENAI_API_KEY", "local-mlx"),
        )
    return LocalBiomedEmbedder(dim=256)
