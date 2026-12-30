"""NCBI PubMed E-utilities tool (esearch + esummary + efetch abstracts)."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from typing import Any

from biomed_agent.http_client import get_with_retry

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _fetch_abstracts(pmids: list[str], extra_params: dict[str, str]) -> dict[str, str]:
    """Fetch concise abstracts via efetch XML for the given PMIDs."""
    if not pmids:
        return {}
    try:
        resp = get_with_retry(
            EFETCH_URL,
            params={"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", **extra_params},
            headers={"Accept": "application/xml"},
            timeout=15.0,
        )
        root = ET.fromstring(resp.text)
    except Exception:
        return {}

    abstracts: dict[str, str] = {}
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//MedlineCitation/PMID")
        if pmid_el is None or not pmid_el.text:
            continue
        pmid = pmid_el.text.strip()
        parts: list[str] = []
        for ab_text in article.findall(".//Abstract/AbstractText"):
            label = ab_text.attrib.get("Label")
            text = "".join(ab_text.itertext()).strip()
            if text:
                parts.append(f"{label}: {text}" if label else text)
        if parts:
            full_abstract = " ".join(parts)
            abstracts[pmid] = full_abstract[:900] + ("..." if len(full_abstract) > 900 else "")
    return abstracts


def search_pubmed(
    query: str,
    limit: int = 5,
    sort: str = "relevance",
) -> dict[str, Any]:
    """Search PubMed via NCBI E-utilities and return article metadata, PMIDs, and abstracts.

    Args:
        query: PubMed search query (supports MeSH terms and boolean operators).
        limit: Maximum number of papers to return (1-15).
        sort: Sort order: 'relevance' or 'pub_date'.
    """
    extra_params: dict[str, str] = {"tool": "BiomedAiAgent"}
    ncbi_email = os.getenv("NCBI_EMAIL")
    if ncbi_email:
        extra_params["email"] = ncbi_email

    search_resp = get_with_retry(
        ESEARCH_URL,
        params={
            "db": "pubmed",
            "term": query,
            "retmax": limit,
            "sort": sort,
            "retmode": "json",
            **extra_params,
        },
        timeout=15.0,
    )
    esearch = search_resp.json().get("esearchresult", {})
    pmids: list[str] = esearch.get("idlist", [])
    if not pmids:
        return {
            "source": "NCBI PubMed E-utilities",
            "query": query,
            "total_hits": int(esearch.get("count", 0) or 0),
            "count": 0,
            "articles": [],
        }

    summary_resp = get_with_retry(
        ESUMMARY_URL,
        params={"db": "pubmed", "id": ",".join(pmids), "retmode": "json", **extra_params},
        timeout=15.0,
    )
    summary_data = summary_resp.json().get("result", {})
    abstracts = _fetch_abstracts(pmids, extra_params)

    articles: list[dict[str, Any]] = []
    for pmid in pmids:
        item = summary_data.get(pmid)
        if not isinstance(item, dict):
            continue
        authors = [a.get("name") for a in item.get("authors", [])[:4] if a.get("name")]
        articles.append(
            {
                "pmid": pmid,
                "citation_id": f"PMID:{pmid}",
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "title": item.get("title"),
                "journal": item.get("source"),
                "pub_date": item.get("pubdate"),
                "authors": authors,
                "abstract": abstracts.get(pmid, ""),
            }
        )

    return {
        "source": "NCBI PubMed E-utilities",
        "query": query,
        "total_hits": int(esearch.get("count", len(articles)) or len(articles)),
        "count": len(articles),
        "articles": articles,
    }
