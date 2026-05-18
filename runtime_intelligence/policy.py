from __future__ import annotations

"""Heuristic support used to prepare and route Gemma runtime calls."""

import re
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit

from runtime_intelligence.llm import sanitize_profile
from runtime_intelligence.models import IntelligenceFunderContext, IntelligencePageDocument
from runtime_intelligence.parsing import normalize_whitespace, sanitize_text, truncate_text


SOFT_ERROR_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_FAST_PATH_LOW_VALUE_PATH_TERMS = (
    "/news/",
    "/press/",
    "/blog/",
    "/campaign/",
    "/campaigns/",
    "/events/",
    "/event/",
    "webinar",
    "/podcast",
    "/people/",
    "/faculty/",
    "/leadership",
    "/clinical-trials",
    "/research-services",
)
_FAST_PATH_NOT_OPPORTUNITY_TERMS = (
    "privacy policy",
    "terms of use",
    "cookie policy",
    "contact us",
    "careers",
    "jobs",
    "news release",
    "press release",
    "annual report",
)
_PROFILE_SUMMARY_TERMS = (
    "mission",
    "about",
    "research",
    "university",
    "foundation",
    "institute",
    "ministry",
    "department",
)
_PROFILE_SPECIFIC_PATH_TERMS = (
    "/about",
    "/about-us",
    "/mission",
    "/our-mission",
    "/what-we-fund",
    "/who-we-are",
    "/strategic-plan",
)
_LOW_VALUE_PROFILE_PATH_TERMS = (
    "/article/",
    "/articles/",
    "/blog/",
    "/event/",
    "/events/",
    "/news/",
    "/press/",
    "/report/",
    "/reports/",
)
_DEEP_NON_PROFILE_PATH_TERMS = (
    "/project/",
    "/projects/",
    "/story/",
    "/stories/",
    "/case-study",
    "/case-studies/",
    "/portfolio/",
    "/awardee",
    "/awardees",
    "/recipient",
    "/recipients",
    "/protagonist",
    "/protagonists",
    "/collaborator",
    "/collaborators",
)
_PROFILE_DISCOVERY_TERMS = {
    "about us",
    "mission",
    "strategic plan",
    "priorities",
    "what we fund",
    "who we support",
    "program areas",
    "research priorities",
}


@dataclass(frozen=True)
class IntelligencePolicyConfig:
    soft_error_status_codes: frozenset[int]
    deadline_hint_re: re.Pattern[str]
    calendar_date_hint_re: re.Pattern[str]
    link_extracted_candidate_min_score: int
    min_link_review_score: int
    profile_link_terms: tuple[str, ...]
    profile_path_seeds: tuple[str, ...]
    solicitation_signal_patterns: tuple[str, ...]
    funding_signal_patterns: tuple[str, ...]
    application_action_patterns: tuple[str, ...]
    application_action_link_patterns: tuple[str, ...]


@dataclass(frozen=True)
class IntelligencePolicyHooks:
    keyword_in_haystack: Callable[[str, str], bool]
    link_score: Callable[[str, str, str], int]
    likely_opportunity_url: Callable[[str, str, str], bool]
    is_generic_profile_only_path: Callable[[str], bool]
    document_text_signal_score: Callable[[IntelligencePageDocument], int]
    looks_like_admissions_application: Callable[[str], bool]
    is_dated_low_value_content_url: Callable[[str], bool]
    is_stale_low_value_archive_url: Callable[[str], bool]
    is_stale_dated_content_url: Callable[[str], bool]
    soft_error_phrase_reason: Callable[[IntelligencePageDocument], str | None]
    normalize_url: Callable[[str], str]


def classification_error_is_timeout(exc: Exception) -> bool:
    lowered = str(exc).lower()
    return isinstance(exc, TimeoutError) or "timed out" in lowered or "timeout" in lowered


def _first_sentence(text: str) -> str | None:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return None
    match = re.search(r"^(.{40,240}?[.!?])\s", cleaned)
    return match.group(1) if match else truncate_text(cleaned, 180)


def _document_candidate_haystack(document: IntelligencePageDocument, char_limit: int = 4_000) -> str:
    return normalize_whitespace(
        " ".join(
            part
            for part in [
                document.final_url,
                document.title or "",
                document.meta_description or "",
                truncate_text(document.text or "", char_limit),
            ]
            if part
        )
    ).lower()


def should_retry_classification_with_short_prompt(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    exc: Exception,
    *,
    config: IntelligencePolicyConfig,
    hooks: IntelligencePolicyHooks,
) -> bool:
    if not classification_error_is_timeout(exc):
        return False
    page_score = hooks.link_score(document.final_url, document.title or "", context.funder_type)
    if page_score >= config.link_extracted_candidate_min_score:
        return True
    if hooks.likely_opportunity_url(document.final_url, document.title or "", context.funder_type):
        return True
    return any(link.score >= config.link_extracted_candidate_min_score for link in document.links[:20])


def fast_path_page_assessment(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    *,
    config: IntelligencePolicyConfig,
    hooks: IntelligencePolicyHooks,
) -> dict[str, object] | None:
    title = sanitize_text(document.title) or ""
    meta = sanitize_text(document.meta_description) or ""
    text_sample = truncate_text(document.text or "", 2_000)
    combined = normalize_whitespace(" ".join(part for part in [title, meta, text_sample, document.final_url] if part)).lower()
    if not combined:
        return None

    if document.status_code in config.soft_error_status_codes or hooks.soft_error_phrase_reason(document):
        return {
            "page_label": "uncertain",
            "confidence": 1.0,
            "reason": "Fast-path technical/access page; skipping Gemma classification.",
            "funder_profile": {},
            "opportunities": [],
            "raw": None,
        }

    if hooks.looks_like_admissions_application(combined):
        return {
            "page_label": "not_opportunity",
            "confidence": 0.95,
            "reason": "Fast-path admissions or student preference application page.",
            "funder_profile": {},
            "opportunities": [],
            "raw": None,
        }

    if (
        hooks.is_dated_low_value_content_url(document.final_url)
        or hooks.is_stale_low_value_archive_url(document.final_url)
        or hooks.is_stale_dated_content_url(document.final_url)
    ):
        return {
            "page_label": "not_opportunity",
            "confidence": 0.9,
            "reason": "Fast-path stale or dated low-value content URL.",
            "funder_profile": {},
            "opportunities": [],
            "raw": None,
        }

    path = urlsplit(hooks.normalize_url(document.final_url)).path.lower()
    has_solicitation_text = any(hooks.keyword_in_haystack(pattern, combined) for pattern in config.solicitation_signal_patterns)
    has_deadline_text = bool(config.deadline_hint_re.search(combined) or config.calendar_date_hint_re.search(combined))
    has_funding_text = any(hooks.keyword_in_haystack(pattern, combined) for pattern in config.funding_signal_patterns)
    has_application_action = any(hooks.keyword_in_haystack(pattern, combined) for pattern in config.application_action_link_patterns)
    has_concrete_opportunity_signal = has_solicitation_text and (has_deadline_text or has_funding_text or has_application_action)

    if hooks.is_generic_profile_only_path(document.final_url) and not has_concrete_opportunity_signal:
        return {
            "page_label": "funder_profile",
            "confidence": 0.86,
            "reason": "Fast-path generic profile or program overview page without concrete opportunity evidence.",
            "funder_profile": {
                "short_description": truncate_text(meta or _first_sentence(document.text or "") or f"{context.funder_name} profile page.", 240),
                "mission": None,
                "what_they_fund": None,
                "who_they_support": None,
                "geographic_focus": None,
            },
            "opportunities": [],
            "raw": None,
        }

    if any(term in path for term in _FAST_PATH_LOW_VALUE_PATH_TERMS) and not has_concrete_opportunity_signal:
        return {
            "page_label": "not_opportunity",
            "confidence": 0.9,
            "reason": "Fast-path low-value news, event, people, or service page without concrete opportunity evidence.",
            "funder_profile": {},
            "opportunities": [],
            "raw": None,
        }

    nomination_like = "nomination" in combined or "nominations" in combined
    if nomination_like and not (has_deadline_text or has_application_action):
        return {
            "page_label": "not_opportunity",
            "confidence": 0.86,
            "reason": "Fast-path nomination page without deadline or submission evidence.",
            "funder_profile": {},
            "opportunities": [],
            "raw": None,
        }

    if any(term in combined for term in _FAST_PATH_NOT_OPPORTUNITY_TERMS) or any(
        segment in path for segment in ("/privacy", "/terms", "/careers", "/jobs", "/press-release")
    ):
        if not any(pattern in combined for pattern in config.solicitation_signal_patterns):
            return {
                "page_label": "not_opportunity",
                "confidence": 0.9,
                "reason": "Fast-path administrative, news, career, or policy page.",
                "funder_profile": {},
                "opportunities": [],
                "raw": None,
            }

    opportunity_like_links = [link for link in document.links[:20] if link.score >= config.min_link_review_score]
    if document.depth == 0 and not opportunity_like_links and not has_solicitation_text and not has_deadline_text:
        if any(term in combined for term in _PROFILE_SUMMARY_TERMS) or has_funding_text:
            return {
                "page_label": "funder_profile",
                "confidence": 0.82,
                "reason": "Fast-path low-opportunity-signal homepage/profile page.",
                "funder_profile": {
                    "short_description": truncate_text(meta or _first_sentence(document.text or "") or f"{context.funder_name} homepage.", 240),
                    "mission": None,
                    "what_they_fund": None,
                    "who_they_support": None,
                    "geographic_focus": None,
                },
                "opportunities": [],
                "raw": None,
            }

    return None


def should_confirm_opportunity_candidate(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    *,
    config: IntelligencePolicyConfig,
    hooks: IntelligencePolicyHooks,
) -> bool:
    title = sanitize_text(document.title) or ""
    haystack = _document_candidate_haystack(document)
    has_solicitation = any(hooks.keyword_in_haystack(pattern, haystack) for pattern in config.solicitation_signal_patterns)
    has_funding = any(hooks.keyword_in_haystack(pattern, haystack) for pattern in config.funding_signal_patterns)
    has_deadline = bool(config.deadline_hint_re.search(haystack) or config.calendar_date_hint_re.search(haystack))
    has_application = any(hooks.keyword_in_haystack(pattern, haystack) for pattern in config.application_action_patterns)
    has_concrete_signal = has_solicitation and (has_deadline or has_application or has_funding)
    if hooks.is_generic_profile_only_path(document.final_url) and not has_concrete_signal:
        return False
    if hooks.likely_opportunity_url(document.final_url, title, context.funder_type):
        return True
    if hooks.link_score(document.final_url, title, context.funder_type) >= config.link_extracted_candidate_min_score and (
        has_solicitation or has_funding or has_deadline or has_application
    ):
        return True
    if any(link.score >= config.link_extracted_candidate_min_score for link in document.links[:20]) and (
        has_solicitation or has_funding or has_deadline or has_application
    ):
        return True
    if has_concrete_signal:
        return True
    return document.fetch_method == "document-text" and hooks.document_text_signal_score(document) >= 20


def should_confirm_profile_candidate(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    existing_profile: dict[str, object] | None,
    opportunity_confirmed: bool,
    *,
    config: IntelligencePolicyConfig,
    hooks: IntelligencePolicyHooks,
) -> bool:
    if opportunity_confirmed and document.depth > 0:
        return False
    haystack = _document_candidate_haystack(document, char_limit=2_500)
    path = urlsplit(hooks.normalize_url(document.final_url)).path.lower()
    title_haystack = normalize_whitespace(" ".join(part for part in [document.title or "", document.meta_description or ""] if part)).lower()
    profile_specific_path = any(term in path for term in _PROFILE_SPECIFIC_PATH_TERMS)
    low_value_profile_path = any(term in path for term in _LOW_VALUE_PROFILE_PATH_TERMS)
    deep_non_profile_path = any(term in path for term in _DEEP_NON_PROFILE_PATH_TERMS)
    if document.depth > 0 and low_value_profile_path and not profile_specific_path:
        return False
    if document.depth > 0 and deep_non_profile_path and not profile_specific_path:
        return False
    profile_terms = set(config.profile_link_terms) | _PROFILE_DISCOVERY_TERMS
    path_profile_signal = profile_specific_path or any(
        path.startswith(profile_path) or f"/{profile_path.strip('/')}" in path for profile_path in config.profile_path_seeds
    )
    title_profile_signal = any(term in title_haystack for term in profile_terms)
    has_profile_signal = any(term in haystack for term in profile_terms) or path_profile_signal or title_profile_signal
    if document.depth > 0 and not (path_profile_signal or title_profile_signal):
        return False
    current_profile = sanitize_profile(existing_profile or {})
    has_missing_fields = not all(current_profile.get(field) for field in current_profile)
    return has_profile_signal or (document.depth == 0 and has_missing_fields and not opportunity_confirmed)


__all__ = [
    "SOFT_ERROR_STATUS_CODES",
    "IntelligencePolicyConfig",
    "IntelligencePolicyHooks",
    "classification_error_is_timeout",
    "fast_path_page_assessment",
    "should_confirm_opportunity_candidate",
    "should_confirm_profile_candidate",
    "should_retry_classification_with_short_prompt",
]