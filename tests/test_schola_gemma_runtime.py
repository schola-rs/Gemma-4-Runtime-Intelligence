from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

from runtime_intelligence import (
    IntelligenceFunderContext,
    IntelligenceHooks,
    IntelligencePageDocument,
    IntelligencePageLink,
    IntelligencePolicyConfig,
    IntelligencePolicyHooks,
    IntelligenceRuntimeConfig,
    classify_page,
    classify_page_for_task,
    extract_manual_opportunities,
    page_needs_translation,
    runtime_error_assessment,
    should_confirm_profile_candidate,
)
from runtime_intelligence.intelligence import deterministic_page_assessment
from runtime_intelligence.prompt_templates import (
    render_low_value_rule_suggestion_prompt,
    render_manual_opportunity_extraction_prompt,
    render_opportunity_confirmation_prompt,
    render_sitemap_url_selection_prompt,
)
from runtime_intelligence.policy import fast_path_page_assessment
from runtime_intelligence.llm import (
    GEMMA_MAX_CONTEXT_TOKENS,
    GEMMA_MAX_PROMPT_CHARS,
    dynamic_ollama_context_tokens,
    ollama_json,
    prompt_page_text,
)
from runtime_intelligence.translation import translate_excerpt


def make_hooks(**overrides: object) -> IntelligenceHooks:
    defaults: dict[str, object] = {
        "fast_path_assessment": lambda context, document: None,
        "language_hint_for_country": lambda country_code: None,
        "page_needs_translation": lambda context, document: False,
        "translate_excerpt": lambda *args, **kwargs: None,
        "should_confirm_opportunity_candidate": lambda context, document: True,
        "should_confirm_profile_candidate": lambda context, document, existing_profile, opportunity_confirmed: False,
        "should_retry_classification_with_short_prompt": lambda context, document, exc: False,
        "classification_error_is_timeout": lambda exc: False,
        "normalize_url": lambda url: url.rstrip("/") if isinstance(url, str) else url,
        "normalize_opportunity_type_value": lambda value: str(value).strip().lower() if value is not None else None,
        "has_extractable_funding_opportunity_evidence": lambda item, url: True,
        "postprocess_opportunity_assessment": lambda context, document, assessment: None,
    }
    defaults.update(overrides)
    return IntelligenceHooks(**defaults)


def make_context(**overrides: object) -> IntelligenceFunderContext:
    defaults: dict[str, object] = {
        "funder_name": "Example Foundation",
        "homepage_url": "https://example.org",
        "funder_type": "foundation",
        "country_code": "ke",
    }
    defaults.update(overrides)
    return IntelligenceFunderContext(**defaults)


def make_runtime(**overrides: object) -> IntelligenceRuntimeConfig:
    defaults: dict[str, object] = {
        "page_char_limit": 12_000,
        "model": "gemma4:e2b",
        "ollama_url": "http://127.0.0.1:11434/api/generate",
        "timeout": 15.0,
        "keep_alive": "30m",
        "context_tokens": 8192,
    }
    defaults.update(overrides)
    return IntelligenceRuntimeConfig(**defaults)


def make_policy_config(**overrides: object) -> IntelligencePolicyConfig:
    defaults: dict[str, object] = {
        "soft_error_status_codes": frozenset({429, 500, 502, 503, 504}),
        "deadline_hint_re": re.compile(r"\bdeadline\b", re.IGNORECASE),
        "calendar_date_hint_re": re.compile(r"\b20\d{2}\b"),
        "link_extracted_candidate_min_score": 5,
        "min_link_review_score": 3,
        "profile_link_terms": ("about", "mission"),
        "profile_path_seeds": ("/about", "/what-we-fund"),
        "solicitation_signal_patterns": ("call for proposals", "notice of funding opportunity"),
        "funding_signal_patterns": ("grant", "funding"),
        "application_action_patterns": ("apply", "submit"),
        "application_action_link_patterns": ("apply", "submit"),
    }
    defaults.update(overrides)
    return IntelligencePolicyConfig(**defaults)


def make_policy_hooks(**overrides: object) -> IntelligencePolicyHooks:
    defaults: dict[str, object] = {
        "keyword_in_haystack": lambda pattern, haystack: pattern in haystack,
        "link_score": lambda url, title, funder_type: 0,
        "likely_opportunity_url": lambda url, title, funder_type: False,
        "is_generic_profile_only_path": lambda url: False,
        "document_text_signal_score": lambda document: 0,
        "looks_like_admissions_application": lambda text: False,
        "is_dated_low_value_content_url": lambda url: False,
        "is_stale_low_value_archive_url": lambda url: False,
        "is_stale_dated_content_url": lambda url: False,
        "soft_error_phrase_reason": lambda document: None,
        "normalize_url": lambda url: url,
    }
    defaults.update(overrides)
    return IntelligencePolicyHooks(**defaults)


class PackageRuntimeTests(unittest.TestCase):
    def test_prompt_rendering_includes_translation_context(self) -> None:
        prompt = render_opportunity_confirmation_prompt(
            page_url="https://example.org/funding/open-call",
            meta_description="Funding opportunities",
            translated_page_text="English translation of the relevant excerpts.",
            page_text="Opportunity details go here.",
        )
        self.assertIn("English translation (if needed):", prompt)
        self.assertIn("https://example.org/funding/open-call", prompt)
        self.assertNotIn("Local Heuristic Context", prompt)
        self.assertNotIn("Homepage:", prompt)
        self.assertNotIn("Candidate links on this page", prompt)

    def test_manual_extraction_prompt_rendering_includes_translation_context(self) -> None:
        prompt = render_manual_opportunity_extraction_prompt(
            page_url="https://example.org/funding/open-call",
            meta_description="Funding opportunities",
            translated_page_text="English translation of the relevant excerpts.",
            page_text="Opportunity details go here.",
        )
        self.assertIn("English translation (if needed):", prompt)
        self.assertIn("https://example.org/funding/open-call", prompt)
        self.assertIn('If the record does not clearly describe a concrete opportunity, return {"opportunities":[]}.', prompt)
        self.assertNotIn("already known to be a funding opportunity page", prompt)
        self.assertNotIn("Do not classify it again", prompt)
        self.assertNotIn("Homepage:", prompt)
        self.assertNotIn("Candidate links on this page", prompt)

    def test_low_value_rule_prompt_renders_with_overlap_candidates(self) -> None:
        prompt = render_low_value_rule_suggestion_prompt(
            funder_name="Example Foundation",
            homepage_url="https://example.org",
            funder_type="foundation",
            type_context="Funds biomedical research.",
            consecutive_low_value_count=6,
            best_priority=4,
            existing_rules_text="- none",
            recent_low_value_pages_text="- https://example.org/news/post-1",
            queued_urls_text="- https://example.org/news/post-2",
            queued_prefixes_text="- /news",
            queued_subdomains_text="- none",
            overlap_rule_candidates_text="- ignored_path_prefixes: /news | recent_low_value_pages=1 | queued_urls=1",
        )
        self.assertIn("Consecutive low-value pages before stop: 6", prompt)
        self.assertIn("Strongest overlap rule candidates:", prompt)
        self.assertIn("ignored_path_prefixes: /news", prompt)
        self.assertIn("prefer returning that single rule", prompt)

    def test_sitemap_url_selection_prompt_renders_language_hint(self) -> None:
        prompt = render_sitemap_url_selection_prompt(
            funder_name="Example Foundation",
            homepage_url="https://example.org",
            funder_type="foundation",
            type_context="Funds biomedical research.",
            language_hint="French",
            selection_limit=12,
            sitemap_entries_text="- score=0 | title=Aide aux chercheurs | url=https://example.org/aide",
        )
        self.assertIn("The heuristic scorer ranked the sitemap entries below for Gemma review.", prompt)
        self.assertIn("Language hint: French", prompt)
        self.assertIn("https://example.org/aide", prompt)

    def test_prompt_page_text_uses_signal_excerpts_for_oversized_html(self) -> None:
        document = IntelligencePageDocument(
            requested_url="https://example.org/long",
            final_url="https://example.org/long",
            normalized_url="https://example.org/long",
            discovered_from_url=None,
            depth=1,
            status_code=200,
            content_type="text/html",
            fetch_error=None,
            fetch_method="simple-http",
            text=(
                "Introductory profile text. " * 220
                + "Applications are due on 30 September 2026 for research grants. "
                + "Eligibility is limited to nonprofit research institutions. "
                + "Closing boilerplate. " * 120
            ),
        )

        rendered = prompt_page_text(document, 4_000)

        self.assertLessEqual(len(rendered), 4_000)
        self.assertIn("[Selected excerpts from later document text]", rendered)
        self.assertIn("Applications are due on 30 September 2026", rendered)

    def test_llm_page_budget_allows_full_text_within_gemma_context_ceiling(self) -> None:
        document = IntelligencePageDocument(
            requested_url="https://example.org/long",
            final_url="https://example.org/long",
            normalized_url="https://example.org/long",
            discovered_from_url=None,
            depth=1,
            status_code=200,
            content_type="text/html",
            fetch_error=None,
            text="A" * 300_000,
        )

        rendered = prompt_page_text(document, GEMMA_MAX_PROMPT_CHARS)

        self.assertEqual(rendered, document.text)

    def test_dynamic_ollama_context_grows_to_fit_prompt_and_clamps_to_gemma_max(self) -> None:
        small_prompt_context = dynamic_ollama_context_tokens("short prompt", 8192)
        large_prompt_context = dynamic_ollama_context_tokens("x" * 300_000, 8192)
        huge_prompt_context = dynamic_ollama_context_tokens("x" * 1_000_000, 8192)

        self.assertEqual(small_prompt_context, 8192)
        self.assertGreater(large_prompt_context, 8192)
        self.assertEqual(huge_prompt_context, GEMMA_MAX_CONTEXT_TOKENS)

    def test_ollama_json_sets_dynamic_num_ctx_for_rendered_prompt(self) -> None:
        captured_payloads: list[dict[str, object]] = []

        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps({"response": "{\"ok\":true}"}).encode("utf-8")

        def fake_urlopen(request: object, timeout: float = 0) -> FakeResponse:
            captured_payloads.append(json.loads(request.data.decode("utf-8")))  # type: ignore[attr-defined]
            return FakeResponse()

        with patch("runtime_intelligence.llm.urlopen", side_effect=fake_urlopen):
            result = ollama_json(
                "x" * 300_000,
                "gemma4:e2b",
                "http://127.0.0.1:11434/api/generate",
                15.0,
                context_tokens=8192,
            )

        self.assertEqual(result, {"ok": True})
        num_ctx = captured_payloads[0]["options"]["num_ctx"]  # type: ignore[index]
        self.assertGreater(num_ctx, 8192)
        self.assertLessEqual(num_ctx, GEMMA_MAX_CONTEXT_TOKENS)

    def test_classify_page_for_task_requires_successful_gemma_for_readable_input(self) -> None:
        document = IntelligencePageDocument(
            requested_url="https://example.org/programs",
            final_url="https://example.org/programs",
            normalized_url="https://example.org/programs",
            discovered_from_url=None,
            depth=1,
            status_code=200,
            content_type="text/html",
            fetch_error=None,
            title="Example program page",
            meta_description="Program overview",
            text="Readable page without funding or profile confirmation signals.",
        )

        with patch("runtime_intelligence.intelligence.ollama_json", side_effect=TimeoutError("ollama timed out")):
            assessment = classify_page_for_task(
                make_context(country_code="fr"),
                document,
                make_runtime(),
                make_hooks(
                    page_needs_translation=lambda context, document: False,
                    should_confirm_opportunity_candidate=lambda context, document: False,
                ),
                rules=None,
                existing_profile=None,
            )

        self.assertEqual(assessment["page_label"], "uncertain")
        self.assertEqual(assessment["raw"]["runtime_error"]["stage"], "classification")
        self.assertTrue(assessment["raw"]["runtime_error"]["is_timeout"])

    def test_deterministic_page_assessment_handles_no_text_without_gemma(self) -> None:
        document = IntelligencePageDocument(
            requested_url="https://example.org/blank",
            final_url="https://example.org/blank",
            normalized_url="https://example.org/blank",
            discovered_from_url=None,
            depth=1,
            status_code=200,
            content_type="text/html",
            fetch_error=None,
            text="",
        )

        assessment = deterministic_page_assessment(make_context(), document, make_hooks())

        self.assertIsNotNone(assessment)
        self.assertEqual(assessment["page_label"], "uncertain")
        self.assertIsNone(assessment["raw"])

    def test_classify_page_confirms_opportunity_detail(self) -> None:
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
            links=[IntelligencePageLink(url="https://example.org/programs/early-career-climate-grant/apply", label="Apply", score=8)],
        )
        raw_response = {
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
                    "application_url": "apply",
                }
            ],
        }

        with patch("runtime_intelligence.intelligence.ollama_json", return_value=raw_response):
            assessment = classify_page(make_context(), document, make_runtime(), make_hooks())

        self.assertEqual(assessment["page_label"], "opportunity_detail")
        self.assertEqual(assessment["raw"]["rejection_reason_category"], "not_applicable")
        self.assertEqual(assessment["opportunities"][0]["application_url"], "https://example.org/programs/early-career-climate-grant/apply")

    def test_classify_page_preserves_confirmed_opportunity_when_profile_confirmation_fails(self) -> None:
        document = IntelligencePageDocument(
            requested_url="https://example.org/",
            final_url="https://example.org/",
            normalized_url="https://example.org",
            discovered_from_url=None,
            depth=0,
            status_code=200,
            content_type="text/html",
            fetch_error=None,
            title="Example Homepage",
            meta_description="Foundation homepage",
            text="Open call for applications with deadline and eligibility details.",
        )
        hooks = make_hooks(
            should_confirm_profile_candidate=lambda context, document, existing_profile, opportunity_confirmed: True,
        )
        raw_response = {
            "is_funding_opportunity_page": True,
            "page_label": "opportunity_detail",
            "confidence": 0.9,
            "reason": "Opportunity confirmed.",
            "opportunities": [
                {
                    "title": "Example Grant",
                    "url": "https://example.org/grant",
                    "status": "open",
                }
            ],
        }

        with patch(
            "runtime_intelligence.intelligence.ollama_json",
            side_effect=[raw_response, ValueError("profile failed")],
        ):
            assessment = classify_page(make_context(country_code=None), document, make_runtime(), hooks)

        self.assertEqual(assessment["page_label"], "opportunity_detail")
        self.assertEqual(assessment["opportunities"][0]["title"], "Example Grant")
        self.assertEqual(assessment["raw"]["rejection_reason_category"], "not_applicable")
        self.assertIsNone(assessment["raw"]["profile_confirmation"])
        self.assertEqual(assessment["raw"]["profile_confirmation_error"]["stage"], "profile_confirmation")
        self.assertEqual(assessment["raw"]["profile_confirmation_error"]["exception_type"], "ValueError")

    def test_classify_page_retries_with_shorter_prompt_after_timeout(self) -> None:
        raw_response = {
            "is_funding_opportunity_page": True,
            "page_label": "opportunity_detail",
            "confidence": 0.88,
            "reason": "Retry succeeded after shrinking the prompt budget.",
            "opportunities": [
                {
                    "title": "Open Science Seed Fund",
                    "url": "https://example.org/programs/open-science-seed-fund",
                    "status": "open",
                }
            ],
        }
        hooks = make_hooks(
            should_retry_classification_with_short_prompt=lambda context, document, exc: True,
        )

        with (
            patch(
                "runtime_intelligence.intelligence.build_opportunity_confirmation_prompt",
                side_effect=lambda context, document, page_char_limit, rules=None, translated_page_text=None: f"prompt:{page_char_limit}",
            ),
            patch(
                "runtime_intelligence.intelligence.ollama_json",
                side_effect=[TimeoutError("ollama timed out"), raw_response],
            ) as mock_ollama_json,
        ):
            assessment = classify_page(
                make_context(),
                IntelligencePageDocument(
                    requested_url="https://example.org/programs/open-science-seed-fund",
                    final_url="https://example.org/programs/open-science-seed-fund",
                    normalized_url="https://example.org/programs/open-science-seed-fund",
                    discovered_from_url="https://example.org/programs",
                    depth=1,
                    status_code=200,
                    content_type="text/html",
                    fetch_error=None,
                    title="Open Science Seed Fund",
                    meta_description="Funding call for reproducibility pilots.",
                    text="Funding call with sufficient signal.",
                ),
                make_runtime(page_char_limit=12_000),
                hooks,
            )

        self.assertEqual(mock_ollama_json.call_count, 2)
        self.assertEqual(mock_ollama_json.call_args_list[0].args[0], "prompt:12000")
        self.assertEqual(mock_ollama_json.call_args_list[1].args[0], "prompt:4000")
        self.assertEqual(assessment["page_label"], "opportunity_detail")

    def test_extract_manual_opportunities_captures_eligibility_from_unstructured_text(self) -> None:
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
        raw_extraction = {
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
                    "application_url": "https://apply.example.org/fellows",
                    "opportunity_number": "CIF-2026-01",
                }
            ]
        }

        with patch("runtime_intelligence.intelligence.ollama_json", return_value=raw_extraction):
            opportunities = extract_manual_opportunities(make_context(), document, make_runtime(), make_hooks())

        self.assertEqual(len(opportunities), 1)
        self.assertEqual(opportunities[0]["type"], "fellowship")
        self.assertEqual(opportunities[0]["opportunity_number"], "CIF-2026-01")

    @patch("runtime_intelligence.translation.ollama_json", side_effect=TimeoutError("ollama timed out"))
    def test_translate_excerpt_reports_none_on_timeout(self, _mock_ollama_json: object) -> None:
        translated = translate_excerpt(
            "Programa de investigación con fecha límite de solicitud y criterios de elegibilidad.",
            language_hint="Spanish",
            model="gemma4:31b",
            ollama_url="http://127.0.0.1:11434/api/generate",
            timeout=15.0,
            keep_alive="30m",
            context_tokens=8192,
        )
        self.assertIsNone(translated)

    def test_page_needs_translation_uses_url_language_when_country_missing(self) -> None:
        text = "Convocatoria de ayudas para investigacion biomedica 2026. " * 8
        document = IntelligencePageDocument(
            requested_url="https://example.org/es/convocatoria",
            final_url="https://example.org/es/convocatoria",
            normalized_url="https://example.org/es/convocatoria",
            discovered_from_url=None,
            depth=1,
            status_code=200,
            content_type="text/html",
            fetch_error=None,
            text=text,
        )

        self.assertTrue(page_needs_translation(make_context(country_code=None), document))

    def test_fast_path_policy_skips_low_value_news_pages(self) -> None:
        assessment = fast_path_page_assessment(
            make_context(country_code=None),
            IntelligencePageDocument(
                requested_url="https://example.org/news/announcement",
                final_url="https://example.org/news/announcement",
                normalized_url="https://example.org/news/announcement",
                discovered_from_url=None,
                depth=1,
                status_code=200,
                content_type="text/html",
                fetch_error=None,
                title="News Release",
                meta_description="Foundation update",
                text="The foundation announced new leadership appointments and community events.",
            ),
            config=make_policy_config(),
            hooks=make_policy_hooks(),
        )

        self.assertIsNotNone(assessment)
        self.assertEqual(assessment["page_label"], "not_opportunity")
        self.assertIn("Fast-path low-value news", assessment["reason"])

    def test_profile_confirmation_accepts_profile_path(self) -> None:
        should_confirm = should_confirm_profile_candidate(
            make_context(country_code=None),
            IntelligencePageDocument(
                requested_url="https://example.org/about",
                final_url="https://example.org/about",
                normalized_url="https://example.org/about",
                discovered_from_url=None,
                depth=1,
                status_code=200,
                content_type="text/html",
                fetch_error=None,
                title="About the Foundation",
                meta_description="Our mission and priorities",
                text="The foundation supports research and education.",
            ),
            {},
            False,
            config=make_policy_config(),
            hooks=make_policy_hooks(normalize_url=lambda url: url),
        )

        self.assertTrue(should_confirm)

    def test_example_scripts_run_from_fresh_checkout(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        expected_markers = {
            "classification_demo.py": "Classification demo",
            "eligibility_extraction_demo.py": "Eligibility extraction demo",
            "translation_review_demo.py": "Translation-assisted review demo",
            "demo_gemma_runtime.py": "Translation-assisted review demo",
        }

        for script_name, expected_marker in expected_markers.items():
            with self.subTest(script=script_name):
                completed = subprocess.run(
                    [sys.executable, str(Path("examples") / script_name)],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, msg=completed.stderr or completed.stdout)
                self.assertIn(expected_marker, completed.stdout)

    def test_runtime_error_assessment_preserves_structured_details(self) -> None:
        assessment = runtime_error_assessment(TimeoutError("classification timed out"), stage="classification")
        self.assertEqual(assessment["page_label"], "uncertain")
        self.assertEqual(assessment["raw"]["runtime_error"]["stage"], "classification")
        self.assertTrue(assessment["raw"]["runtime_error"]["is_timeout"])


if __name__ == "__main__":
    unittest.main()
