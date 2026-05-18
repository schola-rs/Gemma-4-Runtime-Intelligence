from __future__ import annotations

"""Language hinting and Gemma-backed translation helpers."""

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Callable
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from runtime_intelligence import language_rules
from runtime_intelligence.llm import (
    normalized_ollama_context_tokens,
    normalized_ollama_keep_alive,
    ollama_json,
    runtime_error_info,
)
from runtime_intelligence.models import IntelligenceFunderContext, IntelligencePageDocument
from runtime_intelligence.parsing import normalize_whitespace, sanitize_text, truncate_text


_LANGUAGE_NAME_CODES = language_rules.LANGUAGE_NAME_CODES
_SUPPORTED_LANGUAGE_CODES = language_rules.SUPPORTED_LANGUAGE_CODES
_LANGUAGE_QUERY_PARAMS = language_rules.LANGUAGE_QUERY_PARAMS
_KNOWN_REGION_CODES = frozenset(
    {
        "au",
        "ca",
        "cn",
        "de",
        "eu",
        "fr",
        "gb",
        "global",
        "ie",
        "in",
        "it",
        "jp",
        "mx",
        "uk",
        "us",
        "worldwide",
        *language_rules.COUNTRY_LANGUAGE_HINTS.keys(),
    }
)
_NON_ENGLISH_HINT_TOKENS = frozenset(
    {
        "aide",
        "aides",
        "aiuto",
        "appel",
        "ayuda",
        "ayudas",
        "beca",
        "becas",
        "bourse",
        "candidature",
        "convocatoria",
        "convocatorias",
        "edital",
        "eligibilidad",
        "entidades",
        "fecha",
        "financiacion",
        "financiación",
        "investigacion",
        "investigación",
        "lucro",
        "plazo",
        "progetti",
        "projeto",
        "projet",
        "proposta",
        "propostas",
        "propuestas",
        "solicitud",
        "solicitudes",
        "subvencion",
        "subvención",
        "subvenciones",
    }
)


@dataclass(frozen=True)
class LanguageUrlHooks:
    normalize_url: Callable[[str], str]
    canonical_url_key: Callable[[str], str]


_DEFAULT_LANGUAGE_URL_HOOKS = LanguageUrlHooks(
    normalize_url=lambda url: url,
    canonical_url_key=lambda url: url,
)


def language_hint_for_country(country_code: str | None) -> str | None:
    if not country_code:
        return None
    return language_rules.COUNTRY_LANGUAGE_HINTS.get(country_code.lower())


def language_code_for_country(country_code: str | None) -> str | None:
    language_name = language_hint_for_country(country_code)
    if not language_name:
        return None
    return _LANGUAGE_NAME_CODES.get(language_name.lower())


def region_code_for_country(country_code: str | None) -> str | None:
    if not country_code:
        return None
    return country_code.upper()


def parse_language_tag(value: str | None) -> tuple[str | None, str | None]:
    text = sanitize_text(value)
    if not text:
        return None, None
    normalized = text.replace("_", "-").lower()
    parts = [part for part in normalized.split("-") if part]
    if not parts:
        return None, None
    language = parts[0]
    if language not in _SUPPORTED_LANGUAGE_CODES:
        return None, None
    region = next((part.upper() for part in parts[1:] if len(part) == 2 and part.isalpha()), None)
    return language, region


def _default_site_language_codes(country_code: str | None) -> set[str]:
    language_code = language_code_for_country(country_code)
    codes = {"en"}
    if language_code:
        codes.add(language_code)
    return codes


def _path_segments(url: str, *, hooks: LanguageUrlHooks) -> list[str]:
    path = urlsplit(hooks.normalize_url(url)).path
    return [unquote(segment).lower() for segment in path.split("/") if segment]


def _locale_context_from_path(url: str, *, hooks: LanguageUrlHooks) -> tuple[str | None, str | None]:
    segments = _path_segments(url, hooks=hooks)
    if not segments:
        return None, None
    first_language, first_region = parse_language_tag(segments[0])
    if first_language:
        if first_region:
            return first_language, first_region
        if len(segments) > 1 and segments[1] in _KNOWN_REGION_CODES:
            return first_language, segments[1].upper()
        return first_language, None
    if len(segments) > 1 and segments[0] in _KNOWN_REGION_CODES:
        second_language, second_region = parse_language_tag(segments[1])
        if second_language:
            return second_language, second_region or segments[0].upper()
        return None, segments[0].upper()
    if segments[0] in _KNOWN_REGION_CODES:
        return None, segments[0].upper()
    return None, None


def _locale_context_from_query(url: str, *, hooks: LanguageUrlHooks) -> tuple[str | None, str | None]:
    parts = urlsplit(hooks.normalize_url(url))
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key.lower() not in _LANGUAGE_QUERY_PARAMS:
            continue
        language, region = parse_language_tag(value)
        if language or region:
            return language, region
    return None, None


def _canonical_host(hostname: str | None) -> str:
    host = (hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _locale_context_from_host(url: str, *, hooks: LanguageUrlHooks) -> tuple[str | None, str | None]:
    host = _canonical_host(urlsplit(hooks.normalize_url(url)).hostname)
    labels = [label for label in host.split(".") if label]
    if len(labels) < 3:
        return None, None
    language, region = parse_language_tag(labels[0])
    if language:
        return language, region
    return None, None


def infer_url_language(url: str | None, *, hooks: LanguageUrlHooks) -> tuple[str | None, str | None, bool]:
    normalized = hooks.normalize_url(url or "")
    if not normalized:
        return None, None, False
    parts = urlsplit(normalized)
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key.lower() in _LANGUAGE_QUERY_PARAMS:
            language, region = parse_language_tag(value)
            if language:
                return language, region, True
    for segment in [part for part in parts.path.split("/") if part][:3]:
        language, region = parse_language_tag(segment)
        if language:
            return language, region, True
    return None, None, False


def language_neutral_url_key(url: str | None, *, hooks: LanguageUrlHooks) -> str | None:
    normalized = hooks.normalize_url(url or "")
    if not normalized:
        return None
    parts = urlsplit(normalized)
    path_parts: list[str] = []
    removed_language = False
    for segment in [part for part in parts.path.split("/") if part]:
        language, _region = parse_language_tag(segment)
        if language and not removed_language:
            removed_language = True
            continue
        path_parts.append(segment)
    query = urlencode(
        sorted((key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True) if key.lower() not in _LANGUAGE_QUERY_PARAMS)
    )
    neutral_path = "/" + "/".join(path_parts) if path_parts else "/"
    canonical = hooks.canonical_url_key(urlunsplit((parts.scheme, parts.netloc, neutral_path, query, "")))
    return canonical or None


def should_skip_language_region_variant(
    url: str,
    country_code: str | None,
    *,
    hooks: LanguageUrlHooks,
) -> bool:
    language, region = _locale_context_from_query(url, hooks=hooks)
    if not language and not region:
        language, region = _locale_context_from_path(url, hooks=hooks)
    if not language and not region:
        language, region = _locale_context_from_host(url, hooks=hooks)
    if not language and not region:
        return False

    country = region_code_for_country(country_code)
    allowed_languages = _default_site_language_codes(country_code)
    if language and language not in allowed_languages:
        return True
    if region and country and region not in {country, "GLOBAL", "WORLDWIDE"} and language != "en":
        return True
    if region and not country and language not in {None, "en"}:
        return True
    return False


@lru_cache(maxsize=256)
def _translate_excerpt_cached(
    model: str,
    ollama_url: str,
    timeout: float,
    keep_alive: str | None,
    context_tokens: int | None,
    language_hint: str,
    text_signature: str,
) -> str | None:
    prompt = f"""
Translate the following {language_hint} website excerpt into concise English for a funding-discovery classifier.
Keep names, program titles, and proper nouns intact.
Preserve all deadline/date text, funding amounts, eligibility language, application or nomination instructions, opportunity IDs, and URLs exactly enough for extraction. Do not summarize away evidence.
Return only JSON with this schema:
{{"english_text":"..."}}

Excerpt:
{text_signature}
""".strip()
    raw = ollama_json(
        prompt,
        model,
        ollama_url,
        timeout,
        keep_alive=keep_alive,
        context_tokens=context_tokens,
    )
    return sanitize_text(raw.get("english_text"))


def translate_excerpt(
    text: str,
    *,
    language_hint: str,
    model: str,
    ollama_url: str,
    timeout: float,
    keep_alive: str | None = None,
    context_tokens: int | None = None,
    error_sink: Callable[[dict[str, object]], None] | None = None,
    limit: int = 1_200,
) -> str | None:
    snippet = truncate_text(normalize_whitespace(text), limit)
    if not snippet:
        return None
    try:
        return _translate_excerpt_cached(
            model,
            ollama_url,
            timeout,
            normalized_ollama_keep_alive(keep_alive),
            normalized_ollama_context_tokens(context_tokens),
            language_hint,
            snippet,
        )
    except Exception as exc:
        if error_sink is not None:
            error_sink(runtime_error_info(exc, stage="translation"))
        return None


def _likely_non_english_text(text: str) -> bool:
    tokens = [
        token
        for token in re.split(r"[^a-zA-ZÀ-ÿ]+", normalize_whitespace(text).lower())
        if len(token) >= 3
    ]
    if not tokens:
        return False
    hint_hits = sum(token in _NON_ENGLISH_HINT_TOKENS for token in tokens)
    return hint_hits >= 3


def page_needs_translation(context: IntelligenceFunderContext, document: IntelligencePageDocument) -> bool:
    text = document.text or ""
    if len(text) < 200:
        return False
    inferred_url_language, _region, explicit_url_language = infer_url_language(
        document.final_url or document.normalized_url or document.requested_url,
        hooks=_DEFAULT_LANGUAGE_URL_HOOKS,
    )
    if explicit_url_language and inferred_url_language and inferred_url_language != "en":
        return True

    language = language_hint_for_country(context.country_code)
    if language and language.lower() == "english":
        return False

    ascii_letters = sum(1 for char in text if char.isascii() and char.isalpha())
    if ascii_letters < 80:
        return True
    english_markers = sum(text.lower().count(keyword) for keyword in ("grant", "funding", "application", "deadline", "opportunity"))
    if language:
        return english_markers < 2
    if english_markers >= 2:
        return False
    return _likely_non_english_text(text)


__all__ = [
    "LanguageUrlHooks",
    "infer_url_language",
    "language_code_for_country",
    "language_hint_for_country",
    "language_neutral_url_key",
    "page_needs_translation",
    "parse_language_tag",
    "region_code_for_country",
    "should_skip_language_region_variant",
    "translate_excerpt",
]