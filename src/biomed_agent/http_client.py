"""Resilient HTTP helper with retry & exponential backoff for public biomedical APIs."""

from __future__ import annotations

import time
from typing import Any

import httpx

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_HEADERS = {
    "User-Agent": "BiomedAiAgent/0.1 (research-agent; +https://github.com/biomed-ai-agent)",
    "Accept": "application/json",
}


def get_with_retry(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
    max_retries: int = 3,
    backoff_base: float = 0.6,
    client: httpx.Client | None = None,
) -> httpx.Response:
    """Perform an HTTP GET with bounded retries and exponential backoff.

    Handles transient 429/5xx responses and network timeouts gracefully so flaky
    public biomedical endpoints (NCBI, OpenFDA, ChEMBL, ClinicalTrials.gov) do
    not abort an agent trajectory unnecessarily.
    """
    merged_headers = {**DEFAULT_HEADERS, **(headers or {})}
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            if client is not None:
                resp = client.get(url, params=params, headers=merged_headers, timeout=timeout)
            else:
                resp = httpx.get(
                    url,
                    params=params,
                    headers=merged_headers,
                    timeout=timeout,
                    follow_redirects=True,
                )

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries - 1:
                retry_after = resp.headers.get("Retry-After")
                sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else backoff_base * (2**attempt)
                time.sleep(min(sleep_s, 5.0))
                continue

            resp.raise_for_status()
            return resp
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries - 1:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise

    assert last_exc is not None
    raise last_exc
