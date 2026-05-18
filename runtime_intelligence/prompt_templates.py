"""Markdown-backed LLM prompt rendering for runtime intelligence."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path


TEMPLATE_DIR = Path(__file__).with_name("prompts")
PLACEHOLDER_RE = re.compile(r"\{\{([a-z_][a-z0-9_]*)\}\}")


def _translation_block(translated_page_text: str | None) -> str:
    if not translated_page_text:
        return ""
    return f"English translation (if needed):\n{translated_page_text}\n"


@lru_cache(maxsize=None)
def load_prompt_template(template_name: str) -> str:
    return (TEMPLATE_DIR / template_name).read_text(encoding="utf-8").strip()


def render_prompt_template(template_name: str, **context: str) -> str:
    template_text = load_prompt_template(template_name)
    placeholders = {match.group(1) for match in PLACEHOLDER_RE.finditer(template_text)}
    missing = sorted(placeholders.difference(context))
    if missing:
        raise KeyError(f"Missing prompt template values for {template_name}: {', '.join(missing)}")
    return PLACEHOLDER_RE.sub(lambda match: str(context[match.group(1)]), template_text).strip()


def render_opportunity_confirmation_prompt(
    *,
    page_url: str,
    meta_description: str | None,
    translated_page_text: str | None,
    page_text: str,
) -> str:
    return render_prompt_template(
        "opportunity_confirmation.md",
        page_url=page_url,
        meta_description=meta_description or "[none]",
        translation_block=_translation_block(translated_page_text),
        page_text=page_text,
    )


def render_manual_opportunity_extraction_prompt(
    *,
    page_url: str,
    meta_description: str | None,
    translated_page_text: str | None,
    page_text: str,
) -> str:
    return render_prompt_template(
        "manual_opportunity_extraction.md",
        page_url=page_url,
        meta_description=meta_description or "[none]",
        translation_block=_translation_block(translated_page_text),
        page_text=page_text,
    )


def render_profile_confirmation_prompt(
    *,
    funder_name: str,
    homepage_url: str,
    funder_type: str,
    type_context: str | None,
    current_profile_json: str,
    page_url: str,
    page_title: str | None,
    meta_description: str | None,
    translated_page_text: str | None,
    page_text: str,
) -> str:
    return render_prompt_template(
        "profile_confirmation.md",
        funder_name=funder_name,
        homepage_url=homepage_url,
        funder_type=funder_type,
        type_context=type_context or "None",
        current_profile_json=current_profile_json,
        page_url=page_url,
        page_title=page_title or "[no title]",
        meta_description=meta_description or "[none]",
        translation_block=_translation_block(translated_page_text),
        page_text=page_text,
    )


def render_low_value_rule_suggestion_prompt(
    *,
    funder_name: str,
    homepage_url: str,
    funder_type: str,
    type_context: str | None,
    consecutive_low_value_count: int,
    best_priority: int,
    existing_rules_text: str,
    recent_low_value_pages_text: str,
    queued_urls_text: str,
    queued_prefixes_text: str,
    queued_subdomains_text: str,
    overlap_rule_candidates_text: str,
) -> str:
    return render_prompt_template(
        "low_value_rule_suggestion.md",
        funder_name=funder_name,
        homepage_url=homepage_url,
        funder_type=funder_type,
        type_context=type_context or "None",
        consecutive_low_value_count=str(consecutive_low_value_count),
        best_priority=str(best_priority),
        existing_rules_text=existing_rules_text,
        recent_low_value_pages_text=recent_low_value_pages_text,
        queued_urls_text=queued_urls_text,
        queued_prefixes_text=queued_prefixes_text,
        queued_subdomains_text=queued_subdomains_text,
        overlap_rule_candidates_text=overlap_rule_candidates_text,
    )


def render_sitemap_url_selection_prompt(
    *,
    funder_name: str,
    homepage_url: str,
    funder_type: str,
    type_context: str | None,
    language_hint: str | None,
    selection_limit: int,
    sitemap_entries_text: str,
) -> str:
    return render_prompt_template(
        "sitemap_url_selection.md",
        funder_name=funder_name,
        homepage_url=homepage_url,
        funder_type=funder_type,
        type_context=type_context or "None",
        language_hint=language_hint or "unknown",
        selection_limit=str(selection_limit),
        sitemap_entries_text=sitemap_entries_text,
    )


__all__ = [
    "load_prompt_template",
    "render_low_value_rule_suggestion_prompt",
    "render_manual_opportunity_extraction_prompt",
    "render_opportunity_confirmation_prompt",
    "render_profile_confirmation_prompt",
    "render_prompt_template",
    "render_sitemap_url_selection_prompt",
]