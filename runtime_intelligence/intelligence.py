from __future__ import annotations

"""Gemma runtime orchestration over normalized page snapshots."""

from dataclasses import dataclass
from typing import Callable
from urllib.parse import urljoin

from runtime_intelligence.llm import (
    build_manual_opportunity_extraction_prompt,
    build_opportunity_confirmation_prompt,
    build_profile_confirmation_prompt,
    ollama_json,
    runtime_error_info,
    sanitize_profile,
)
from runtime_intelligence.models import IntelligenceFunderContext, IntelligencePageDocument
from runtime_intelligence.parsing import (
    normalize_confidence,
    normalize_whitespace,
    sanitize_number,
    sanitize_text,
    sanitize_text_list,
)


PAGE_LABELS = {"funder_profile", "opportunity_detail", "opportunity_index", "not_opportunity", "uncertain"}
OPPORTUNITY_STATUSES = {"open", "recurring", "closed", "unknown"}


@dataclass(frozen=True)
class IntelligenceRuntimeConfig:
    page_char_limit: int
    model: str
    ollama_url: str
    timeout: float
    keep_alive: str | None = None
    context_tokens: int | None = None


@dataclass(frozen=True)
class IntelligenceHooks:
    fast_path_assessment: Callable[[IntelligenceFunderContext, IntelligencePageDocument], dict[str, object] | None]
    language_hint_for_country: Callable[[str | None], str | None]
    page_needs_translation: Callable[[IntelligenceFunderContext, IntelligencePageDocument], bool]
    translate_excerpt: Callable[..., str | None]
    should_confirm_opportunity_candidate: Callable[[IntelligenceFunderContext, IntelligencePageDocument], bool]
    should_confirm_profile_candidate: Callable[[IntelligenceFunderContext, IntelligencePageDocument, dict[str, object] | None, bool], bool]
    should_retry_classification_with_short_prompt: Callable[[IntelligenceFunderContext, IntelligencePageDocument, Exception], bool]
    classification_error_is_timeout: Callable[[Exception], bool]
    normalize_url: Callable[[str], str]
    normalize_opportunity_type_value: Callable[[object], str | None]
    has_extractable_funding_opportunity_evidence: Callable[[dict[str, object], str | None], bool]
    postprocess_opportunity_assessment: Callable[[IntelligenceFunderContext, IntelligencePageDocument, dict[str, object]], None]


def _translated_page_text(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    runtime: IntelligenceRuntimeConfig,
    hooks: IntelligenceHooks,
) -> tuple[str | None, dict[str, object] | None]:
    if not hooks.page_needs_translation(context, document):
        return None, None
    translation_error: dict[str, object] | None = None

    def record_error(error: dict[str, object]) -> None:
        nonlocal translation_error
        translation_error = error

    translated = hooks.translate_excerpt(
        document.text,
        language_hint=hooks.language_hint_for_country(context.country_code) or "the site's local language",
        model=runtime.model,
        ollama_url=runtime.ollama_url,
        timeout=runtime.timeout,
        keep_alive=runtime.keep_alive,
        context_tokens=runtime.context_tokens,
        error_sink=record_error,
    )
    return translated, translation_error


def _trueish(value: object) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return False


def _absolute_url(base_url: str, raw_url: str | None, normalize_url: Callable[[str], str]) -> str | None:
    if not raw_url:
        return None
    return normalize_url(urljoin(base_url, raw_url))


def sanitize_assessment(
    assessment: dict[str, object],
    base_url: str,
    *,
    hooks: IntelligenceHooks,
) -> dict[str, object]:
    label = sanitize_text(assessment.get("page_label")) or "uncertain"
    if label not in PAGE_LABELS:
        label = "uncertain"
    profile = sanitize_profile(assessment.get("funder_profile"))
    opportunities: list[dict[str, object]] = []
    raw_opportunities = assessment.get("opportunities")
    if isinstance(raw_opportunities, list):
        for item in raw_opportunities:
            if not isinstance(item, dict):
                continue
            title = sanitize_text(item.get("title"))
            if not title:
                continue
            status = sanitize_text(item.get("status")) or "unknown"
            if status not in OPPORTUNITY_STATUSES:
                status = "unknown"
            raw_url = sanitize_text(item.get("url"))
            absolute_url = _absolute_url(base_url, raw_url, hooks.normalize_url)
            raw_application_url = sanitize_text(item.get("application_url"))
            absolute_application_url = _absolute_url(base_url, raw_application_url, hooks.normalize_url)
            opportunities.append(
                {
                    "title": title,
                    "url": absolute_url,
                    "summary": sanitize_text(item.get("summary")),
                    "status": status,
                    "due_date": sanitize_text(item.get("due_date")),
                    "open_date": sanitize_text(item.get("open_date")),
                    "deadline_text": sanitize_text(item.get("deadline_text")),
                    "amount_text": sanitize_text(item.get("amount_text")),
                    "amount_min": sanitize_number(item.get("amount_min")),
                    "amount_max": sanitize_number(item.get("amount_max")),
                    "currency": sanitize_text(item.get("currency")) or "USD",
                    "eligibility_text": sanitize_text(item.get("eligibility_text")),
                    "eligibility_requirements": sanitize_text(item.get("eligibility_requirements")),
                    "application_text": sanitize_text(item.get("application_text")),
                    "application_url": absolute_application_url,
                    "opportunity_number": sanitize_text(item.get("opportunity_number")),
                    "contact_info": sanitize_text(item.get("contact_info")),
                    "location_text": sanitize_text(item.get("location_text")),
                }
            )
    if label in {"opportunity_index", "opportunity_detail"} and not any(
        hooks.has_extractable_funding_opportunity_evidence(
            item,
            sanitize_text(item.get("url")) or sanitize_text(item.get("application_url")),
        )
        for item in opportunities
    ):
        label = "funder_profile" if any(profile.values()) else "not_opportunity"
    return {
        "page_label": label,
        "confidence": normalize_confidence(assessment.get("confidence")),
        "reason": sanitize_text(assessment.get("reason")),
        "funder_profile": profile,
        "opportunities": opportunities,
    }


def sanitize_manual_extraction(
    raw: object,
    base_url: str,
    *,
    hooks: IntelligenceHooks,
) -> list[dict[str, object]]:
    if not isinstance(raw, dict):
        return []
    raw_opportunities = raw.get("opportunities")
    if isinstance(raw_opportunities, dict):
        raw_opportunities = [raw_opportunities]
    if not isinstance(raw_opportunities, list):
        return []
    opportunities: list[dict[str, object]] = []
    for item in raw_opportunities:
        if not isinstance(item, dict):
            continue
        title = sanitize_text(item.get("title"))
        if not title:
            continue
        status = sanitize_text(item.get("status")) or "unknown"
        if status not in OPPORTUNITY_STATUSES:
            status = "unknown"
        raw_url = sanitize_text(item.get("url"))
        absolute_url = _absolute_url(base_url, raw_url, hooks.normalize_url)
        raw_application_url = sanitize_text(item.get("application_url"))
        absolute_application_url = _absolute_url(base_url, raw_application_url, hooks.normalize_url)
        opportunities.append(
            {
                "title": title,
                "type": hooks.normalize_opportunity_type_value(item.get("type")),
                "url": absolute_url,
                "summary": sanitize_text(item.get("summary")),
                "status": status,
                "due_date": sanitize_text(item.get("due_date")),
                "open_date": sanitize_text(item.get("open_date")),
                "deadline_text": sanitize_text(item.get("deadline_text")),
                "amount_text": sanitize_text(item.get("amount_text")),
                "amount_min": sanitize_number(item.get("amount_min")),
                "amount_max": sanitize_number(item.get("amount_max")),
                "currency": sanitize_text(item.get("currency")) or "USD",
                "eligibility_text": sanitize_text(item.get("eligibility_text")),
                "eligibility_requirements": sanitize_text(item.get("eligibility_requirements")),
                "application_text": sanitize_text(item.get("application_text")),
                "application_url": absolute_application_url,
                "opportunity_number": sanitize_text(item.get("opportunity_number")),
                "contact_info": sanitize_text(item.get("contact_info")),
                "location_text": sanitize_text(item.get("location_text")),
            }
        )
    return opportunities


def runtime_error_assessment(exc: Exception, *, stage: str) -> dict[str, object]:
    error = runtime_error_info(exc, stage=stage)
    return {
        "page_label": "uncertain",
        "confidence": 0.0,
        "reason": f"{stage} error: {error['message']}",
        "funder_profile": {},
        "opportunities": [],
        "raw": {"runtime_error": error},
    }


def classify_page(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    runtime: IntelligenceRuntimeConfig,
    hooks: IntelligenceHooks,
    *,
    rules: dict[str, object] | None = None,
    existing_profile: dict[str, object] | None = None,
) -> dict[str, object]:
    if not normalize_whitespace(document.text or ""):
        raise ValueError("No readable HTML text was extracted from the page.")

    translated_page_text: str | None = None
    translation_error: dict[str, object] | None = None
    translation_checked = False

    def ensure_translated_page_text() -> str | None:
        nonlocal translated_page_text, translation_error, translation_checked
        if not translation_checked:
            translated_page_text, translation_error = _translated_page_text(context, document, runtime, hooks)
            translation_checked = True
        return translated_page_text

    raw_opportunity: dict[str, object] | None = None
    raw_profile: dict[str, object] | None = None
    opportunity_assessment: dict[str, object] = {
        "page_label": "not_opportunity",
        "confidence": 0.78,
        "reason": "No strong funding opportunity confirmation signal was found.",
        "funder_profile": {},
        "opportunities": [],
    }

    prompt_translation = ensure_translated_page_text()
    opportunity_prompt = build_opportunity_confirmation_prompt(
        context,
        document,
        runtime.page_char_limit,
        rules=rules,
        translated_page_text=prompt_translation,
    )
    try:
        raw_opportunity = ollama_json(
            opportunity_prompt,
            runtime.model,
            runtime.ollama_url,
            runtime.timeout,
            keep_alive=runtime.keep_alive,
            context_tokens=runtime.context_tokens,
        )
    except Exception as exc:
        if runtime.page_char_limit <= 0:
            raise
        short_page_char_limit = min(runtime.page_char_limit, 4_000)
        if short_page_char_limit >= runtime.page_char_limit or not hooks.should_retry_classification_with_short_prompt(context, document, exc):
            raise
        short_prompt = build_opportunity_confirmation_prompt(
            context,
            document,
            short_page_char_limit,
            rules=rules,
            translated_page_text=prompt_translation,
        )
        raw_opportunity = ollama_json(
            short_prompt,
            runtime.model,
            runtime.ollama_url,
            runtime.timeout,
            keep_alive=runtime.keep_alive,
            context_tokens=runtime.context_tokens,
        )

    opportunity_label = sanitize_text(raw_opportunity.get("page_label")) or "uncertain"
    if raw_opportunity.get("is_funding_opportunity_page") is False:
        opportunity_label = "not_opportunity"
    if opportunity_label not in {"opportunity_index", "opportunity_detail", "not_opportunity", "uncertain"}:
        opportunity_label = "uncertain"
    raw_opportunities = raw_opportunity.get("opportunities")
    rejection_reason_category = sanitize_text(raw_opportunity.get("rejection_reason_category"))
    rejection_reasons = sanitize_text_list(raw_opportunity.get("rejection_reasons"))
    missing_opportunity_evidence = sanitize_text_list(raw_opportunity.get("missing_opportunity_evidence"))
    if opportunity_label == "uncertain" and not raw_opportunities and len(normalize_whitespace(document.text or "")) >= 180:
        opportunity_label = "not_opportunity"
        raw_opportunity["page_label"] = "not_opportunity"
        raw_opportunity["is_funding_opportunity_page"] = False
        raw_opportunity["reason"] = sanitize_text(raw_opportunity.get("reason")) or "Readable record did not provide concrete evidence of a specific funding opportunity."
        rejection_reason_category = rejection_reason_category or "insufficient_specificity"
        if not rejection_reasons:
            rejection_reasons = ["readable record lacked concrete funding opportunity evidence"]
        if not missing_opportunity_evidence:
            missing_opportunity_evidence = ["application_or_nomination_route", "deadline_or_window", "current_or_recurring_cycle"]
        raw_opportunity["rejection_reason_category"] = rejection_reason_category
        raw_opportunity["rejection_reasons"] = rejection_reasons
        raw_opportunity["missing_opportunity_evidence"] = missing_opportunity_evidence

    opportunity_assessment = sanitize_assessment(
        {
            "page_label": opportunity_label,
            "confidence": raw_opportunity.get("confidence"),
            "reason": raw_opportunity.get("reason"),
            "funder_profile": {},
            "opportunities": raw_opportunities,
        },
        document.final_url,
        hooks=hooks,
    )

    hooks.postprocess_opportunity_assessment(context, document, opportunity_assessment)

    opportunities = opportunity_assessment.get("opportunities")
    if not isinstance(opportunities, list):
        opportunities = []
    opportunity_confirmed = bool(opportunities)
    if raw_opportunity is not None:
        rejection_reason_category = sanitize_text(raw_opportunity.get("rejection_reason_category"))
        rejection_reasons = sanitize_text_list(raw_opportunity.get("rejection_reasons"))
        missing_opportunity_evidence = sanitize_text_list(raw_opportunity.get("missing_opportunity_evidence"))
    else:
        rejection_reason_category = None
        rejection_reasons = []
        missing_opportunity_evidence = []
    if opportunity_confirmed:
        rejection_reason_category = "not_applicable"
        rejection_reasons = []
        missing_opportunity_evidence = []
    elif raw_opportunity is not None:
        rejection_reason_category = rejection_reason_category or "other_non_opportunity"
        if not rejection_reasons:
            fallback_reason = sanitize_text(opportunity_assessment.get("reason"))
            if fallback_reason:
                rejection_reasons = [fallback_reason]

    profile: dict[str, object] = {}
    profile_confidence: float | None = None
    profile_reason: str | None = None
    profile_runtime_error: dict[str, object] | None = None
    if hooks.should_confirm_profile_candidate(context, document, existing_profile, opportunity_confirmed=opportunity_confirmed):
        prompt_translation = ensure_translated_page_text()
        try:
            profile_prompt = build_profile_confirmation_prompt(
                context,
                document,
                runtime.page_char_limit,
                existing_profile,
                translated_page_text=prompt_translation,
            )
            raw_profile = ollama_json(
                profile_prompt,
                runtime.model,
                runtime.ollama_url,
                runtime.timeout,
                keep_alive=runtime.keep_alive,
                context_tokens=runtime.context_tokens,
            )
        except Exception as exc:
            if runtime.page_char_limit <= 0:
                raise
            short_page_char_limit = min(runtime.page_char_limit, 3_000)
            if short_page_char_limit >= runtime.page_char_limit or not hooks.classification_error_is_timeout(exc):
                if not opportunity_confirmed:
                    raise
                profile_runtime_error = runtime_error_info(exc, stage="profile_confirmation")
            else:
                try:
                    raw_profile = ollama_json(
                        build_profile_confirmation_prompt(
                            context,
                            document,
                            short_page_char_limit,
                            existing_profile,
                            translated_page_text=prompt_translation,
                        ),
                        runtime.model,
                        runtime.ollama_url,
                        runtime.timeout,
                        keep_alive=runtime.keep_alive,
                        context_tokens=runtime.context_tokens,
                    )
                except Exception as retry_exc:
                    if not opportunity_confirmed:
                        raise
                    profile_runtime_error = runtime_error_info(retry_exc, stage="profile_confirmation")
        if raw_profile is not None:
            profile_confidence = normalize_confidence(raw_profile.get("confidence"))
            profile_reason = sanitize_text(raw_profile.get("reason"))
            candidate_profile = sanitize_profile(raw_profile.get("funder_profile"))
            if _trueish(raw_profile.get("enhances_profile")) and any(candidate_profile.values()):
                profile = candidate_profile

    if opportunity_confirmed:
        page_label = sanitize_text(opportunity_assessment.get("page_label")) or "opportunity_detail"
        if page_label not in {"opportunity_index", "opportunity_detail"}:
            page_label = "opportunity_index" if len(opportunities) > 1 else "opportunity_detail"
        confidence = normalize_confidence(opportunity_assessment.get("confidence"))
        reason = sanitize_text(opportunity_assessment.get("reason")) or "Confirmed funding opportunity evidence."
    elif any(profile.values()):
        page_label = "funder_profile"
        confidence = profile_confidence
        reason = profile_reason or "Confirmed profile data that enhances the existing funder profile."
    else:
        page_label = sanitize_text(opportunity_assessment.get("page_label")) or "not_opportunity"
        if page_label in {"opportunity_index", "opportunity_detail"}:
            page_label = "not_opportunity"
        confidence = normalize_confidence(opportunity_assessment.get("confidence"))
        reason = sanitize_text(opportunity_assessment.get("reason")) or profile_reason or "No confirmed opportunity or profile enhancement."

    combined_raw = {
        "page_label": page_label,
        "confidence": confidence,
        "reason": reason,
        "rejection_reason_category": rejection_reason_category,
        "rejection_reasons": rejection_reasons,
        "missing_opportunity_evidence": missing_opportunity_evidence,
        "funder_profile": profile,
        "opportunities": opportunities,
        "opportunity_confirmation": raw_opportunity,
        "profile_confirmation": raw_profile,
        "profile_confirmation_error": profile_runtime_error,
        "translation_error": translation_error,
    }
    return {
        "page_label": page_label,
        "confidence": confidence,
        "reason": reason,
        "funder_profile": profile,
        "opportunities": opportunities,
        "raw": combined_raw,
        "_links_seen": [{"url": link.url, "label": link.label} for link in document.links if link.score > 0][:20],
    }


def classify_page_for_task(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    runtime: IntelligenceRuntimeConfig,
    hooks: IntelligenceHooks,
    rules: dict[str, object] | None,
    existing_profile: dict[str, object] | None,
) -> dict[str, object]:
    try:
        return classify_page(
            context,
            document,
            runtime,
            hooks,
            rules=rules,
            existing_profile=existing_profile,
        )
    except Exception as exc:
        return runtime_error_assessment(exc, stage="classification")


def deterministic_page_assessment(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    hooks: IntelligenceHooks,
) -> dict[str, object] | None:
    if not document.text:
        return {
            "page_label": "uncertain",
            "confidence": 0.0,
            "reason": "No readable HTML text was extracted from the page.",
            "funder_profile": {},
            "opportunities": [],
            "raw": None,
        }
    return hooks.fast_path_assessment(context, document)


def extract_manual_opportunities(
    context: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    runtime: IntelligenceRuntimeConfig,
    hooks: IntelligenceHooks,
    *,
    on_runtime_issue: Callable[[dict[str, object]], None] | None = None,
) -> list[dict[str, object]]:
    translated_page_text, translation_error = _translated_page_text(context, document, runtime, hooks)
    if translation_error is not None and on_runtime_issue is not None:
        on_runtime_issue(translation_error)
    extraction_prompt = build_manual_opportunity_extraction_prompt(
        context,
        document,
        runtime.page_char_limit,
        translated_page_text=translated_page_text,
    )
    try:
        raw_extraction = ollama_json(
            extraction_prompt,
            runtime.model,
            runtime.ollama_url,
            runtime.timeout,
            keep_alive=runtime.keep_alive,
            context_tokens=runtime.context_tokens,
        )
    except Exception as exc:
        if on_runtime_issue is not None:
            on_runtime_issue(runtime_error_info(exc, stage="manual_extraction"))
        raise
    return sanitize_manual_extraction(raw_extraction, document.final_url, hooks=hooks)


__all__ = [
    "IntelligenceHooks",
    "IntelligenceRuntimeConfig",
    "classify_page",
    "classify_page_for_task",
    "deterministic_page_assessment",
    "extract_manual_opportunities",
    "runtime_error_assessment",
    "sanitize_manual_extraction",
]
