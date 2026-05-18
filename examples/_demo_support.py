from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from runtime_intelligence import (
    IntelligenceFunderContext,
    IntelligenceHooks,
    IntelligencePageDocument,
    IntelligenceRuntimeConfig,
    classify_page,
    extract_manual_opportunities,
    page_needs_translation,
    translate_excerpt,
)


def make_context(*, country_code: str | None = "ke") -> IntelligenceFunderContext:
    return IntelligenceFunderContext(
        funder_name="Example Foundation",
        homepage_url="https://example.org",
        funder_type="foundation",
        country_code=country_code,
    )


def make_runtime() -> IntelligenceRuntimeConfig:
    return IntelligenceRuntimeConfig(
        page_char_limit=12_000,
        model="gemma4:e2b",
        ollama_url="http://127.0.0.1:11434/api/generate",
        timeout=15.0,
        keep_alive="30m",
        context_tokens=8192,
    )


def make_hooks() -> IntelligenceHooks:
    return IntelligenceHooks(
        fast_path_assessment=lambda context, document: None,
        language_hint_for_country=lambda country_code: None,
        page_needs_translation=lambda context, document: False,
        translate_excerpt=lambda *args, **kwargs: None,
        should_confirm_opportunity_candidate=lambda context, document: True,
        should_confirm_profile_candidate=lambda context, document, existing_profile, opportunity_confirmed: False,
        should_retry_classification_with_short_prompt=lambda context, document, exc: False,
        classification_error_is_timeout=lambda exc: False,
        normalize_url=lambda url: url.rstrip("/"),
        normalize_opportunity_type_value=lambda value: str(value).strip().lower() if value is not None else None,
        has_extractable_funding_opportunity_evidence=lambda item, url: True,
        postprocess_opportunity_assessment=lambda context, document, assessment: None,
    )


def classification_fixture() -> tuple[IntelligencePageDocument, dict[str, object]]:
    document = IntelligencePageDocument(
        requested_url="https://example.org/programs/early-career-climate-grant/",
        final_url="https://example.org/programs/early-career-climate-grant/",
        normalized_url="https://example.org/programs/early-career-climate-grant",
        discovered_from_url="https://example.org/programs",
        depth=1,
        status_code=200,
        content_type="text/html",
        fetch_error=None,
        title="Early Career Climate Grant 2026",
        meta_description="Up to USD 75,000 for East African climate resilience pilots.",
        text=(
            "Applicants must be nonprofit organizations or public universities based in Kenya, Uganda, or Tanzania with at least three years of audited operations. "
            "Applications close on 30 September 2026. Grants of up to USD 75,000 are available. "
            "Apply through the online grants portal with a concept note and audited accounts."
        ),
    )
    response = {
        "is_funding_opportunity_page": True,
        "page_label": "opportunity_detail",
        "confidence": 0.94,
        "reason": "The page provides a live application route, deadline, funding amount, and eligibility criteria.",
        "opportunities": [
            {
                "title": "Early Career Climate Grant 2026",
                "url": "https://example.org/programs/early-career-climate-grant",
                "status": "open",
                "due_date": "2026-09-30",
                "amount_text": "Up to USD 75,000",
                "amount_max": 75000,
                "currency": "USD",
                "eligibility_requirements": "Applicants must be nonprofit organizations or public universities based in Kenya, Uganda, or Tanzania with at least three years of audited operations.",
                "application_text": "Apply through the online grants portal with a concept note and audited accounts.",
                "application_url": "https://example.org/programs/early-career-climate-grant/apply",
            }
        ],
    }
    return document, response


def extraction_fixture() -> tuple[IntelligencePageDocument, dict[str, object]]:
    document = IntelligencePageDocument(
        requested_url="https://example.org/files/climate-innovation-fellows-2026.pdf",
        final_url="https://example.org/files/climate-innovation-fellows-2026.pdf",
        normalized_url="https://example.org/files/climate-innovation-fellows-2026.pdf",
        discovered_from_url="https://example.org/programs",
        depth=1,
        status_code=200,
        content_type="application/pdf",
        fetch_error=None,
        fetch_method="document-text",
        title="Climate Innovation Fellows 2026 brochure",
        meta_description="Brochure describing eligibility, award size, and submission requirements.",
        text=(
            "Lead applicants must be nonprofit organizations, public universities, or hospital-based research centers located in Kenya, Uganda, Tanzania, or Rwanda. "
            "The lead institution must have operated for at least three years and submit audited financial statements. "
            "Awards range from USD 25,000 to USD 75,000. Full proposals are due 15 October 2026 at 17:00 EAT. "
            "Submit a concept note, budget, and institutional letter of support through the online portal."
        ),
    )
    response = {
        "opportunities": [
            {
                "title": "Climate Innovation Fellows 2026",
                "type": "Fellowship",
                "url": "https://example.org/files/climate-innovation-fellows-2026.pdf",
                "status": "open",
                "due_date": "2026-10-15",
                "amount_min": 25000,
                "amount_max": 75000,
                "currency": "USD",
                "eligibility_requirements": "Lead applicants must be nonprofit organizations, public universities, or hospital-based research centers located in Kenya, Uganda, Tanzania, or Rwanda; the lead institution must have operated for at least three years and submit audited financial statements.",
                "application_text": "Submit a concept note, budget, and institutional letter of support through the online portal.",
                "application_url": "https://apply.example.org/fellows",
            }
        ]
    }
    return document, response


def translation_fixture() -> tuple[IntelligenceFunderContext, IntelligencePageDocument, str]:
    context = make_context(country_code=None)
    document = IntelligencePageDocument(
        requested_url="https://example.org/es/convocatoria",
        final_url="https://example.org/es/convocatoria",
        normalized_url="https://example.org/es/convocatoria",
        discovered_from_url=None,
        depth=1,
        status_code=200,
        content_type="text/html",
        fetch_error=None,
        title="Convocatoria de ayudas para investigacion biomedica 2026",
        meta_description="Ayudas para universidades publicas y entidades sin animo de lucro.",
        text=(
            "Convocatoria de ayudas para investigacion biomedica 2026. "
            "Plazo de solicitud: 15 de octubre de 2026. "
            "Podran solicitarla universidades publicas y entidades sin animo de lucro. "
            "La solicitud se presentara a traves del portal en linea. "
        )
        * 3,
    )
    translation = (
        "Biomedical research grant call 2026. Application deadline: 15 October 2026. "
        "Public universities and nonprofit entities may apply. Submit through the online portal."
    )
    return context, document, translation


def run_classification_demo() -> dict[str, object]:
    context = make_context()
    runtime = make_runtime()
    hooks = make_hooks()
    document, response = classification_fixture()
    with patch("runtime_intelligence.intelligence.ollama_json", return_value=response):
        assessment = classify_page(context, document, runtime, hooks)
    return {
        "page_url": document.final_url,
        "input_excerpt": document.text,
        "assessment": {
            "page_label": assessment["page_label"],
            "confidence": assessment["confidence"],
            "reason": assessment["reason"],
            "opportunities": assessment["opportunities"],
        },
    }


def run_extraction_demo() -> dict[str, object]:
    context = make_context()
    runtime = make_runtime()
    hooks = make_hooks()
    document, response = extraction_fixture()
    with patch("runtime_intelligence.intelligence.ollama_json", return_value=response):
        opportunities = extract_manual_opportunities(context, document, runtime, hooks)
    return {
        "page_url": document.final_url,
        "input_excerpt": document.text,
        "opportunities": opportunities,
    }


def run_translation_review_demo() -> dict[str, object]:
    context, document, english_text = translation_fixture()
    runtime = make_runtime()
    with patch("runtime_intelligence.translation.ollama_json", return_value={"english_text": english_text}):
        translated_excerpt = translate_excerpt(
            document.text or "",
            language_hint="Spanish",
            model=runtime.model,
            ollama_url=runtime.ollama_url,
            timeout=runtime.timeout,
            keep_alive=runtime.keep_alive,
            context_tokens=runtime.context_tokens,
        )
    return {
        "page_url": document.final_url,
        "input_excerpt": document.text,
        "page_needs_translation": page_needs_translation(context, document),
        "translated_excerpt": translated_excerpt,
    }


def print_demo(title: str, payload: object) -> None:
    print(title)
    print(json.dumps(payload, indent=2))