from __future__ import annotations

"""Gemma/Ollama runtime helpers for page classification."""

import json
import math
from collections.abc import Callable
from urllib.request import Request, urlopen

from runtime_intelligence import funder_types, prompt_templates
from runtime_intelligence.models import IntelligenceFunderContext, IntelligencePageDocument
from runtime_intelligence.parsing import sanitize_text, truncate_text
from runtime_intelligence.signal_tables import DOCUMENT_SIGNAL_EXCERPT_TERMS


DEFAULT_OLLAMA_KEEP_ALIVE = "30m"
MAX_PAGE_TEXT_DB_CHARS = 10_000_000
DEFAULT_LLM_PAGE_TEXT_BUDGET_CHARS = 120_000
MIN_LLM_PAGE_TEXT_BUDGET_CHARS = 12_000
GEMMA_MAX_CONTEXT_TOKENS = 131_072
MIN_DYNAMIC_OLLAMA_CONTEXT_TOKENS = 8_192
OLLAMA_CONTEXT_RESPONSE_MARGIN_TOKENS = 4_096
OLLAMA_CONTEXT_CHARS_PER_TOKEN = 3
OLLAMA_CONTEXT_RESERVED_PROMPT_CHARS = 8_000
GEMMA_MAX_PROMPT_CHARS = max(
    MIN_LLM_PAGE_TEXT_BUDGET_CHARS,
    ((GEMMA_MAX_CONTEXT_TOKENS - OLLAMA_CONTEXT_RESPONSE_MARGIN_TOKENS) * OLLAMA_CONTEXT_CHARS_PER_TOKEN)
    - OLLAMA_CONTEXT_RESERVED_PROMPT_CHARS,
)


def normalized_ollama_keep_alive(keep_alive: str | None) -> str | None:
    if not isinstance(keep_alive, str):
        return None
    stripped = keep_alive.strip()
    return stripped or None


def normalized_ollama_context_tokens(context_tokens: int | None) -> int | None:
    return context_tokens if isinstance(context_tokens, int) and context_tokens > 0 else None


def llm_page_text_budget_chars(context_tokens: int | None = None) -> int:
    return GEMMA_MAX_PROMPT_CHARS


def dynamic_ollama_context_tokens(prompt: str, context_tokens: int | None = None) -> int:
    configured_context_tokens = normalized_ollama_context_tokens(context_tokens) or 0
    estimated_prompt_tokens = max(1, math.ceil(len(prompt) / OLLAMA_CONTEXT_CHARS_PER_TOKEN))
    requested_context_tokens = max(
        MIN_DYNAMIC_OLLAMA_CONTEXT_TOKENS,
        configured_context_tokens,
        estimated_prompt_tokens + OLLAMA_CONTEXT_RESPONSE_MARGIN_TOKENS,
    )
    return min(requested_context_tokens, GEMMA_MAX_CONTEXT_TOKENS)


def apply_page_text_db_safeguard(
    document: IntelligencePageDocument,
    *,
    log_warning: Callable[[str], None] | None = None,
) -> int:
    text = document.text or ""
    observed_chars = len(text)
    if observed_chars > MAX_PAGE_TEXT_DB_CHARS:
        if log_warning is not None:
            page_url = document.final_url or document.requested_url or "[unknown page]"
            log_warning(
                f"warning: {page_url} produced {observed_chars:,} text chars; truncating to the database safeguard of {MAX_PAGE_TEXT_DB_CHARS:,} chars"
            )
        document.text = text[:MAX_PAGE_TEXT_DB_CHARS]
    return observed_chars


def oversized_page_text_review_reason(
    document: IntelligencePageDocument,
    *,
    step_name: str,
    observed_chars: int | None = None,
    page_char_limit: int | None = None,
    context_tokens: int | None = None,
) -> str | None:
    text = document.text or ""
    if not text:
        return None
    observed = observed_chars if observed_chars is not None else len(text)
    limit = page_char_limit if page_char_limit is not None else llm_page_text_budget_chars(context_tokens)
    if observed <= limit:
        return None
    configured_context_tokens = normalized_ollama_context_tokens(context_tokens)
    if configured_context_tokens:
        limit_note = f"configured Ollama context window of {configured_context_tokens:,} tokens (~{limit:,} chars budget)"
    else:
        limit_note = f"default prompt safety budget of {limit:,} chars"
    return f"page text too large for {step_name} ({observed:,} chars exceeds the {limit_note})"


def runtime_error_info(exc: Exception, *, stage: str) -> dict[str, object]:
    message = sanitize_text(str(exc)) or exc.__class__.__name__
    lowered = message.lower()
    return {
        "stage": stage,
        "exception_type": exc.__class__.__name__,
        "message": message,
        "is_timeout": isinstance(exc, TimeoutError) or "timed out" in lowered or "timeout" in lowered,
    }


def ollama_json(
    prompt: str,
    model: str,
    ollama_url: str,
    timeout: float,
    *,
    keep_alive: str | None = DEFAULT_OLLAMA_KEEP_ALIVE,
    context_tokens: int | None = None,
) -> dict[str, object]:
    options: dict[str, object] = {"temperature": 0}
    options["num_ctx"] = dynamic_ollama_context_tokens(prompt, context_tokens)
    request_body: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": options,
    }
    configured_keep_alive = normalized_ollama_keep_alive(keep_alive)
    if configured_keep_alive:
        request_body["keep_alive"] = configured_keep_alive
    payload = json.dumps(request_body).encode("utf-8")
    request = Request(
        ollama_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        outer = json.loads(response.read().decode("utf-8"))
    raw = outer.get("response")
    if not isinstance(raw, str):
        raise ValueError("Ollama response did not include a string 'response' field")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Ollama JSON payload was not an object")
    return parsed


def prompt_page_text(document: IntelligencePageDocument, page_char_limit: int) -> str:
    text = document.text or ""
    if page_char_limit <= 0:
        return text
    if len(text) <= page_char_limit:
        return truncate_text(text, page_char_limit)
    head_limit = min(max(3_000, page_char_limit // 2), page_char_limit)
    head = truncate_text(text, head_limit)
    lower_text = text.lower()
    parts = [head, "[Selected excerpts from later document text]"]
    ranges: list[tuple[int, int]] = []
    remaining = max(0, page_char_limit - len(head) - 400)
    for term in DOCUMENT_SIGNAL_EXCERPT_TERMS:
        idx = lower_text.find(term.lower(), head_limit)
        if idx < 0:
            continue
        chunk_budget = max(0, remaining - len(f"[excerpt around {term}]\n") - 2)
        if chunk_budget < 240:
            continue
        before = min(350, chunk_budget // 3)
        after = max(200, chunk_budget - before)
        start = max(head_limit, idx - before)
        end = min(len(text), idx + after)
        if any(start <= old_end and end >= old_start for old_start, old_end in ranges):
            continue
        excerpt = text[start:end].strip()
        if not excerpt:
            continue
        chunk = f"[excerpt around {term}]\n{excerpt}"
        if len(chunk) + 2 > remaining:
            continue
        parts.append(chunk)
        ranges.append((start, end))
        remaining -= len(chunk) + 2
        if remaining < 800:
            break
    if remaining >= 800:
        tail = text[-min(remaining, 1_600) :].strip()
        if tail:
            parts.append(f"[document tail]\n{tail}")
    return truncate_text("\n\n".join(parts), page_char_limit)


def candidate_links_text(document: IntelligencePageDocument, limit: int = 12) -> str:
    positive_links = [link for link in document.links if link.score > 0]
    positive_links.sort(key=lambda link: (-link.score, -(len(link.label or "")), link.url))
    strong_links = [link for link in positive_links if link.score >= 3]
    selected_links = strong_links[: min(limit, 8)] or positive_links[: min(limit, 4)]
    return "\n".join(f"- {link.label or '[no anchor text]'} -> {link.url}" for link in selected_links) or "- none"


def low_value_rule_existing_rules_text(rules: dict[str, object] | None = None) -> str:
    rules = rules or {}
    prioritized_paths = rules.get("prioritized_paths", []) if isinstance(rules.get("prioritized_paths"), list) else []
    ignored_path_prefixes = rules.get("ignored_path_prefixes", []) if isinstance(rules.get("ignored_path_prefixes"), list) else []
    excluded_subdomains = rules.get("excluded_subdomains", []) if isinstance(rules.get("excluded_subdomains"), list) else []
    blocked_fragments = rules.get("blocked_path_fragments", []) if isinstance(rules.get("blocked_path_fragments"), list) else []
    return "\n".join(
        [
            f"Prioritized paths: {', '.join(prioritized_paths[:5]) if prioritized_paths else 'None'}",
            f"Ignored path prefixes: {', '.join(ignored_path_prefixes[:8]) if ignored_path_prefixes else 'None'}",
            f"Excluded subdomains: {', '.join(excluded_subdomains[:8]) if excluded_subdomains else 'None'}",
            f"Blocked path fragments: {', '.join(blocked_fragments[:6]) if blocked_fragments else 'None'}",
        ]
    )


def build_opportunity_confirmation_prompt(
    seed: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    page_char_limit: int,
    rules: dict[str, object] | None = None,
    translated_page_text: str | None = None,
) -> str:
    page_text = prompt_page_text(document, page_char_limit)
    return prompt_templates.render_opportunity_confirmation_prompt(
        page_url=document.final_url,
        meta_description=document.meta_description,
        translated_page_text=translated_page_text,
        page_text=page_text,
    )


def build_manual_opportunity_extraction_prompt(
    seed: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    page_char_limit: int,
    translated_page_text: str | None = None,
) -> str:
    page_text = prompt_page_text(document, page_char_limit)
    return prompt_templates.render_manual_opportunity_extraction_prompt(
        page_url=document.final_url,
        meta_description=document.meta_description,
        translated_page_text=translated_page_text,
        page_text=page_text,
    )


def sanitize_profile(profile: object) -> dict[str, object]:
    if not isinstance(profile, dict):
        return {}
    return {
        "short_description": sanitize_text(profile.get("short_description")),
        "mission": sanitize_text(profile.get("mission")),
        "what_they_fund": sanitize_text(profile.get("what_they_fund")),
        "who_they_support": sanitize_text(profile.get("who_they_support")),
        "geographic_focus": sanitize_text(profile.get("geographic_focus")),
    }


def build_profile_confirmation_prompt(
    seed: IntelligenceFunderContext,
    document: IntelligencePageDocument,
    page_char_limit: int,
    existing_profile: dict[str, object] | None,
    translated_page_text: str | None = None,
) -> str:
    page_text = prompt_page_text(document, page_char_limit)
    current_profile = sanitize_profile(existing_profile or {})
    return prompt_templates.render_profile_confirmation_prompt(
        funder_name=seed.funder_name,
        homepage_url=seed.homepage_url,
        funder_type=seed.funder_type,
        type_context=funder_types.get_prompt_context(seed.funder_type),
        current_profile_json=json.dumps(current_profile, ensure_ascii=False, separators=(",", ":")),
        page_url=document.final_url,
        page_title=document.title,
        meta_description=document.meta_description,
        translated_page_text=translated_page_text,
        page_text=page_text,
    )


def build_low_value_rule_suggestion_prompt(
    seed: IntelligenceFunderContext,
    *,
    rules: dict[str, object] | None,
    consecutive_low_value_count: int,
    best_priority: int,
    recent_page_summaries: list[str],
    queued_url_summaries: list[str],
    queued_prefix_summaries: list[str],
    queued_subdomain_summaries: list[str],
    overlap_rule_candidate_summaries: list[str],
) -> str:
    return prompt_templates.render_low_value_rule_suggestion_prompt(
        funder_name=seed.funder_name,
        homepage_url=seed.homepage_url,
        funder_type=seed.funder_type,
        type_context=funder_types.get_prompt_context(seed.funder_type),
        consecutive_low_value_count=consecutive_low_value_count,
        best_priority=best_priority,
        existing_rules_text=low_value_rule_existing_rules_text(rules),
        recent_low_value_pages_text="\n".join(recent_page_summaries) or "- none",
        queued_urls_text="\n".join(queued_url_summaries) or "- none",
        queued_prefixes_text="\n".join(queued_prefix_summaries) or "- none",
        queued_subdomains_text="\n".join(queued_subdomain_summaries) or "- none",
        overlap_rule_candidates_text="\n".join(overlap_rule_candidate_summaries) or "- none",
    )


def build_sitemap_url_selection_prompt(
    seed: IntelligenceFunderContext,
    *,
    homepage_url: str,
    language_hint: str | None,
    selection_limit: int,
    sitemap_entry_summaries: list[str],
) -> str:
    return prompt_templates.render_sitemap_url_selection_prompt(
        funder_name=seed.funder_name,
        homepage_url=homepage_url,
        funder_type=seed.funder_type,
        type_context=funder_types.get_prompt_context(seed.funder_type),
        language_hint=language_hint,
        selection_limit=selection_limit,
        sitemap_entries_text="\n".join(sitemap_entry_summaries) or "- none",
    )


__all__ = [
    "DEFAULT_OLLAMA_KEEP_ALIVE",
    "GEMMA_MAX_CONTEXT_TOKENS",
    "GEMMA_MAX_PROMPT_CHARS",
    "MAX_PAGE_TEXT_DB_CHARS",
    "apply_page_text_db_safeguard",
    "build_low_value_rule_suggestion_prompt",
    "build_manual_opportunity_extraction_prompt",
    "build_opportunity_confirmation_prompt",
    "build_profile_confirmation_prompt",
    "build_sitemap_url_selection_prompt",
    "dynamic_ollama_context_tokens",
    "candidate_links_text",
    "llm_page_text_budget_chars",
    "low_value_rule_existing_rules_text",
    "normalized_ollama_context_tokens",
    "normalized_ollama_keep_alive",
    "ollama_json",
    "oversized_page_text_review_reason",
    "runtime_error_info",
    "sanitize_profile",
]
