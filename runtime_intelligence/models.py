from __future__ import annotations

"""Crawler-independent data models for runtime intelligence tasks."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class IntelligenceFunderContext:
    """Minimal organization context needed to interpret a page with Gemma."""

    funder_name: str
    homepage_url: str
    funder_type: str = "other"
    country_code: str | None = None
    funder_id: str = ""
    funder_source: str = ""
    funder_source_id: str = ""


@dataclass(frozen=True)
class IntelligencePageLink:
    """Normalized link evidence surfaced to runtime intelligence."""

    url: str
    label: str
    score: int


@dataclass
class IntelligencePageDocument:
    """A page snapshot detached from crawl orchestration and persistence concerns."""

    requested_url: str
    final_url: str
    normalized_url: str
    discovered_from_url: str | None
    depth: int
    status_code: int | None
    content_type: str | None
    fetch_error: str | None
    fetch_method: str = "simple-http"
    hydration_reason: str | None = None
    manual_review_reason: str | None = None
    title: str | None = None
    meta_description: str | None = None
    text: str = ""
    links: list[IntelligencePageLink] = field(default_factory=list)


__all__ = [
    "IntelligenceFunderContext",
    "IntelligencePageDocument",
    "IntelligencePageLink",
]