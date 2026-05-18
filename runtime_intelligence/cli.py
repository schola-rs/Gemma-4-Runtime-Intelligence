from __future__ import annotations

"""Command-line interface for classifying or extracting from piped content."""

import argparse
from dataclasses import dataclass
import json
import re
import sys
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from runtime_intelligence.intelligence import IntelligenceHooks, IntelligenceRuntimeConfig, classify_page_for_task, extract_manual_opportunities
from runtime_intelligence.llm import GEMMA_MAX_PROMPT_CHARS, build_sitemap_url_selection_prompt, ollama_json, runtime_error_info
from runtime_intelligence.models import IntelligenceFunderContext, IntelligencePageDocument, IntelligencePageLink
from runtime_intelligence.parsing import normalize_whitespace, sanitize_text
from runtime_intelligence.policy import (
    SOFT_ERROR_STATUS_CODES,
    IntelligencePolicyConfig,
    IntelligencePolicyHooks,
    classification_error_is_timeout,
    fast_path_page_assessment,
    should_confirm_opportunity_candidate,
    should_confirm_profile_candidate,
    should_retry_classification_with_short_prompt,
)
from runtime_intelligence.translation import language_hint_for_country, page_needs_translation, translate_excerpt


_BLOCK_TAGS = {
    "article",
    "aside",
    "br",
    "div",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "li",
    "main",
    "ol",
    "p",
    "section",
    "td",
    "tr",
    "ul",
}
_HTML_DETECTION_RE = re.compile(r"<(?:!doctype|html|head|body|title|meta|p|div|span|article|section|a)\b", re.IGNORECASE)
_GENERIC_PROFILE_PATHS = frozenset({"", "/", "/about", "/about-us", "/mission", "/our-mission", "/what-we-fund", "/who-we-are"})
_OPPORTUNITY_URL_TERMS = (
    "grant",
    "funding",
    "opportunity",
    "apply",
    "application",
    "call",
    "fellowship",
    "scholarship",
    "award",
    "proposal",
)
_ADMISSIONS_TERMS = (
    "admissions",
    "undergraduate admission",
    "graduate admission",
    "student application",
    "apply for admission",
)
_SOFT_ERROR_PHRASES = (
    "access denied",
    "forbidden",
    "service unavailable",
    "temporarily unavailable",
    "too many requests",
    "captcha",
    "enable javascript",
)
_SITEMAP_ENTRY_RE = re.compile(r"<loc>\s*(?P<loc>[^<\s]+)\s*</loc>(?P<meta>.*?)(?=<loc>|$)", re.IGNORECASE | re.DOTALL)
_SITEMAP_TITLE_RE = re.compile(r"<(?:[^:>]+:)?title>\s*([^<]+)\s*</", re.IGNORECASE)
_SITEMAP_NEGATIVE_PATH_TERMS = (
    "/about",
    "/blog",
    "/career",
    "/careers",
    "/contact",
    "/directory",
    "/event",
    "/events",
    "/faculty",
    "/jobs",
    "/mission",
    "/news",
    "/people",
    "/press",
    "/privacy",
    "/profile",
    "/profiles",
    "/staff",
    "/story",
    "/stories",
    "/terms",
)
_SITEMAP_SELECTION_LIMIT = 12
_SITEMAP_PROMPT_CANDIDATE_LIMIT = 120
_SITEMAP_PAGE_REVIEW_LIMIT = 3
_FETCH_READ_LIMIT_BYTES = 2_000_000


@dataclass(frozen=True)
class _SitemapEntry:
    url: str
    score: int
    should_review: bool
    title: str = ""


@dataclass
class _SitemapStats:
    attempted_sitemaps: int = 0
    fetched_sitemaps: int = 0
    failed_sitemaps: int = 0
    child_sitemaps: int = 0
    url_entries: int = 0


class _PipedHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str | None = None
        self.meta_description: str | None = None
        self._text_chunks: list[str] = []
        self._ignored_depth = 0
        self._in_title = False
        self._current_anchor_href: str | None = None
        self._current_anchor_chunks: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered_tag = tag.lower()
        attr_map = {key.lower(): (value or "") for key, value in attrs}
        if lowered_tag in {"script", "style", "noscript"}:
            self._ignored_depth += 1
            return
        if lowered_tag == "title":
            self._in_title = True
            return
        if lowered_tag == "meta":
            name = attr_map.get("name", "").lower()
            prop = attr_map.get("property", "").lower()
            if (name == "description" or prop == "og:description") and not self.meta_description:
                self.meta_description = sanitize_text(attr_map.get("content"))
            return
        if lowered_tag == "a":
            href = sanitize_text(attr_map.get("href"))
            if href:
                self._current_anchor_href = href
                self._current_anchor_chunks = []
        if lowered_tag in _BLOCK_TAGS:
            self._text_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lowered_tag = tag.lower()
        if lowered_tag in {"script", "style", "noscript"}:
            self._ignored_depth = max(0, self._ignored_depth - 1)
            return
        if lowered_tag == "title":
            self._in_title = False
            return
        if lowered_tag == "a" and self._current_anchor_href:
            label = normalize_whitespace(" ".join(self._current_anchor_chunks))
            self.links.append((self._current_anchor_href, label or self._current_anchor_href))
            self._current_anchor_href = None
            self._current_anchor_chunks = []
        if lowered_tag in _BLOCK_TAGS:
            self._text_chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignored_depth > 0:
            return
        if self._in_title:
            title_part = sanitize_text(data)
            if title_part:
                self.title = normalize_whitespace(" ".join(part for part in [self.title or "", title_part] if part))
            return
        cleaned = sanitize_text(data)
        if not cleaned:
            return
        self._text_chunks.append(cleaned)
        if self._current_anchor_href:
            self._current_anchor_chunks.append(cleaned)

    def extracted_text(self) -> str:
        return normalize_whitespace(" ".join(self._text_chunks))


def _normalize_url(url: str) -> str:
    cleaned = sanitize_text(url) or ""
    if not cleaned:
        return ""
    return cleaned.rstrip("/") or cleaned


def _looks_like_html(text: str) -> bool:
    return bool(_HTML_DETECTION_RE.search(text))


def _homepage_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme and parts.netloc:
        return urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    return "https://example.org"


def _browser_headers(accept: str) -> dict[str, str]:
    return {
        "User-Agent": "schola-gemma-runtime/0.1.0",
        "Accept": accept,
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }


def _canonical_host(hostname: str | None) -> str:
    host = (hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _same_site(url: str, homepage_url: str) -> bool:
    candidate_host = _canonical_host(urlsplit(_normalize_url(url)).hostname)
    homepage_host = _canonical_host(urlsplit(_normalize_url(homepage_url)).hostname)
    if not candidate_host or not homepage_host:
        return False
    return (
        candidate_host == homepage_host
        or candidate_host.endswith(f".{homepage_host}")
        or homepage_host.endswith(f".{candidate_host}")
    )


def _looks_like_sitemap_url(url: str) -> bool:
    lower_path = urlsplit(url).path.lower()
    leaf = lower_path.rsplit("/", 1)[-1]
    return lower_path.endswith((".xml", ".xml.gz")) or "sitemap" in leaf


def _score_sitemap_url(url: str, title: str = "", funder_type: str = "other") -> int:
    haystack = f"{url} {title} {funder_type}".lower()
    score = _link_score(url, title, funder_type)
    for term in ("deadline", "closing date", "call for proposals", "notice of funding opportunity"):
        if term in haystack:
            score += 3
    if url.lower().endswith(".pdf"):
        score += 1
    if _is_dated_low_value_content_url(url):
        score -= 8
    if any(term in url.lower() for term in _SITEMAP_NEGATIVE_PATH_TERMS):
        score -= 6
    if any(term in haystack for term in _ADMISSIONS_TERMS):
        score -= 8
    return score


def _fetch_text_response(url: str, *, accept: str, timeout: float) -> tuple[str, int | None, str | None, str]:
    request = Request(url, headers=_browser_headers(accept))
    with urlopen(request, timeout=timeout) as response:
        final_url = _normalize_url(response.geturl() or url)
        status_code = getattr(response, "status", None)
        headers = response.headers
        content_type = headers.get_content_type() if hasattr(headers, "get_content_type") else sanitize_text(headers.get("Content-Type"))
        charset = headers.get_content_charset() if hasattr(headers, "get_content_charset") else None
        raw = response.read(_FETCH_READ_LIMIT_BYTES)
    return final_url, status_code, content_type, raw.decode(charset or "utf-8", errors="replace")


def _default_funder_name_for_url(url: str) -> str:
    host = _canonical_host(urlsplit(_normalize_url(url)).hostname)
    return host or "Sitemap Input"


def _sitemap_entry_summaries_for_gemma(entries: list[_SitemapEntry], *, limit: int) -> list[str]:
    summaries: list[str] = []
    for entry in entries[:limit]:
        title_text = f" | title={entry.title}" if entry.title else ""
        summaries.append(f"- score={entry.score}{title_text} | url={entry.url}")
    return summaries


def _selected_sitemap_urls_from_gemma_response(response: dict[str, object]) -> list[str]:
    raw_urls = response.get("urls")
    if raw_urls is None:
        raw_urls = response.get("promising_urls")
    if isinstance(raw_urls, dict):
        raw_urls = [raw_urls]
    if not isinstance(raw_urls, list):
        return []
    selected: list[str] = []
    for item in raw_urls:
        raw_url = sanitize_text(item.get("url")) if isinstance(item, dict) else sanitize_text(item)
        normalized = _normalize_url(raw_url or "")
        if normalized and normalized not in selected:
            selected.append(normalized)
    return selected


def _fetch_sitemap_entries(sitemap_url: str, *, homepage_url: str, timeout: float, funder_type: str) -> tuple[list[_SitemapEntry], _SitemapStats]:
    pending = [_normalize_url(sitemap_url)]
    seen: set[str] = set()
    scored: dict[str, _SitemapEntry] = {}
    stats = _SitemapStats()

    while pending:
        current = pending.pop(0)
        if not current or current in seen:
            continue
        seen.add(current)
        stats.attempted_sitemaps += 1
        try:
            _final_url, _status_code, _content_type, payload = _fetch_text_response(
                current,
                accept="application/xml,text/xml,*/*;q=0.1",
                timeout=timeout,
            )
        except Exception:
            stats.failed_sitemaps += 1
            continue

        stats.fetched_sitemaps += 1
        sitemap_index_payload = "<sitemapindex" in payload.lower()
        for entry_match in _SITEMAP_ENTRY_RE.finditer(payload):
            loc = _normalize_url(entry_match.group("loc").strip())
            if not loc or not _same_site(loc, homepage_url):
                continue
            if sitemap_index_payload or _looks_like_sitemap_url(loc):
                if loc not in seen and loc not in pending:
                    pending.append(loc)
                    stats.child_sitemaps += 1
                continue
            meta_text = entry_match.group("meta") or ""
            title_match = _SITEMAP_TITLE_RE.search(meta_text)
            title = sanitize_text(title_match.group(1) if title_match else "") or ""
            stats.url_entries += 1
            score = _score_sitemap_url(loc, title, funder_type)
            should_review = score > 0 or _likely_opportunity_url(loc, title or loc, funder_type)
            existing = scored.get(loc)
            if existing is None or score > existing.score:
                scored[loc] = _SitemapEntry(url=loc, score=score, should_review=should_review, title=title)

    ranked = sorted(scored.values(), key=lambda item: (-item.score, item.url))
    return ranked, stats


def _document_from_fetched_url(url: str, *, funder_type: str, timeout: float) -> IntelligencePageDocument:
    final_url, status_code, content_type, body = _fetch_text_response(
        url,
        accept="text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
        timeout=timeout,
    )
    title: str | None = None
    meta_description: str | None = None
    links: list[IntelligencePageLink] = []
    text = body
    normalized_content_type = (content_type or "").lower()
    if "html" in normalized_content_type or _looks_like_html(body):
        parser = _PipedHtmlParser()
        parser.feed(body)
        parser.close()
        text = parser.extracted_text()
        title = parser.title
        meta_description = parser.meta_description
        links = _build_links(parser.links, base_url=final_url, funder_type=funder_type)
        content_type = content_type or "text/html"
    else:
        text = normalize_whitespace(body)
        content_type = content_type or "text/plain"
    return IntelligencePageDocument(
        requested_url=_normalize_url(url),
        final_url=final_url,
        normalized_url=final_url,
        discovered_from_url=None,
        depth=0,
        status_code=status_code,
        content_type=content_type,
        fetch_error=None,
        fetch_method="live-fetch",
        title=title,
        meta_description=meta_description,
        text=text,
        links=links,
    )


def _verify_ollama_ready(runtime: IntelligenceRuntimeConfig) -> None:
    ollama_json(
        'Return exactly {"ok":true}.',
        runtime.model,
        runtime.ollama_url,
        runtime.timeout,
        keep_alive=runtime.keep_alive,
        context_tokens=runtime.context_tokens,
    )


def _default_policy_config() -> IntelligencePolicyConfig:
    return IntelligencePolicyConfig(
        soft_error_status_codes=SOFT_ERROR_STATUS_CODES,
        deadline_hint_re=re.compile(r"\b(deadline|due date|closing date|closes?|applications close|proposal due)\b", re.IGNORECASE),
        calendar_date_hint_re=re.compile(
            r"\b(20\d{2}|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
            re.IGNORECASE,
        ),
        link_extracted_candidate_min_score=5,
        min_link_review_score=3,
        profile_link_terms=("about", "mission", "priorities", "what we fund", "who we support"),
        profile_path_seeds=("/about", "/mission", "/what-we-fund", "/who-we-are", "/priorities"),
        solicitation_signal_patterns=(
            "call for proposals",
            "funding opportunity",
            "grant program",
            "request for proposals",
            "notice of funding opportunity",
            "fellowship",
            "scholarship",
        ),
        funding_signal_patterns=("grant", "funding", "award", "awards", "budget", "fellowship", "scholarship", "prize"),
        application_action_patterns=("apply", "application", "submit", "nominate", "proposal"),
        application_action_link_patterns=("apply", "application", "submit", "nominate", "proposal"),
    )


def _keyword_in_haystack(pattern: str, haystack: str) -> bool:
    return pattern.lower() in haystack.lower()


def _likely_opportunity_url(url: str, title: str, funder_type: str) -> bool:
    haystack = f"{url} {title} {funder_type}".lower()
    return any(term in haystack for term in _OPPORTUNITY_URL_TERMS)


def _link_score(url: str, title: str, funder_type: str) -> int:
    haystack = f"{url} {title} {funder_type}".lower()
    score = 0
    for term in _OPPORTUNITY_URL_TERMS:
        if term in haystack:
            score += 2
    if url.lower().endswith(".pdf"):
        score += 1
    return min(score, 10)


def _is_generic_profile_only_path(url: str) -> bool:
    path = urlsplit(_normalize_url(url)).path.lower()
    return path in _GENERIC_PROFILE_PATHS


def _document_text_signal_score(document: IntelligencePageDocument) -> int:
    haystack = normalize_whitespace(
        " ".join(part for part in [document.title or "", document.meta_description or "", document.text or ""] if part)
    ).lower()
    score = 0
    for term in ("grant", "funding", "opportunity", "award", "fellowship", "scholarship"):
        if term in haystack:
            score += 6
    for term in ("deadline", "due date", "applications close", "submit", "apply"):
        if term in haystack:
            score += 4
    return score


def _looks_like_admissions_application(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in _ADMISSIONS_TERMS)


def _is_dated_low_value_content_url(url: str) -> bool:
    lowered = url.lower()
    return bool(re.search(r"/(?:news|press|blog)/20(?:0\d|1\d|2[0-4])", lowered))


def _soft_error_phrase_reason(document: IntelligencePageDocument) -> str | None:
    haystack = normalize_whitespace(
        " ".join(part for part in [document.title or "", document.meta_description or "", document.text[:800]] if part)
    ).lower()
    return next((phrase for phrase in _SOFT_ERROR_PHRASES if phrase in haystack), None)


def _normalize_opportunity_type_value(value: object) -> str | None:
    text = sanitize_text(value)
    return text.lower() if text else None


def _has_extractable_funding_opportunity_evidence(item: dict[str, object], url: str | None) -> bool:
    if not sanitize_text(item.get("title")):
        return False
    if url:
        return True
    if any(item.get(field) is not None for field in ("amount_min", "amount_max")):
        return True
    return any(
        sanitize_text(item.get(field))
        for field in ("due_date", "deadline_text", "amount_text", "eligibility_requirements", "application_text")
    )


def _default_hooks() -> IntelligenceHooks:
    config = _default_policy_config()
    policy_hooks = IntelligencePolicyHooks(
        keyword_in_haystack=_keyword_in_haystack,
        link_score=_link_score,
        likely_opportunity_url=_likely_opportunity_url,
        is_generic_profile_only_path=_is_generic_profile_only_path,
        document_text_signal_score=_document_text_signal_score,
        looks_like_admissions_application=_looks_like_admissions_application,
        is_dated_low_value_content_url=_is_dated_low_value_content_url,
        is_stale_low_value_archive_url=lambda url: False,
        is_stale_dated_content_url=lambda url: False,
        soft_error_phrase_reason=_soft_error_phrase_reason,
        normalize_url=_normalize_url,
    )
    return IntelligenceHooks(
        fast_path_assessment=lambda context, document: None,
        language_hint_for_country=language_hint_for_country,
        page_needs_translation=page_needs_translation,
        translate_excerpt=translate_excerpt,
        should_confirm_opportunity_candidate=lambda context, document: True,
        should_confirm_profile_candidate=lambda context, document, existing_profile, opportunity_confirmed: should_confirm_profile_candidate(
            context,
            document,
            existing_profile,
            opportunity_confirmed,
            config=config,
            hooks=policy_hooks,
        ),
        should_retry_classification_with_short_prompt=lambda context, document, exc: should_retry_classification_with_short_prompt(
            context,
            document,
            exc,
            config=config,
            hooks=policy_hooks,
        ),
        classification_error_is_timeout=classification_error_is_timeout,
        normalize_url=_normalize_url,
        normalize_opportunity_type_value=_normalize_opportunity_type_value,
        has_extractable_funding_opportunity_evidence=_has_extractable_funding_opportunity_evidence,
        postprocess_opportunity_assessment=lambda context, document, assessment: None,
    )


def _build_links(raw_links: list[tuple[str, str]], *, base_url: str, funder_type: str) -> list[IntelligencePageLink]:
    links: list[IntelligencePageLink] = []
    for href, label in raw_links[:20]:
        absolute_url = _normalize_url(urljoin(base_url, href))
        links.append(
            IntelligencePageLink(
                url=absolute_url,
                label=label,
                score=_link_score(absolute_url, label, funder_type),
            )
        )
    return links


def _document_from_input(args: argparse.Namespace, stdin_text: str) -> IntelligencePageDocument:
    requested_url = _normalize_url(args.url)
    input_format = args.stdin_format
    if input_format == "auto":
        input_format = "html" if _looks_like_html(stdin_text) else "text"

    title = sanitize_text(args.title)
    meta_description = sanitize_text(args.meta_description)
    links: list[IntelligencePageLink] = []
    content_type = sanitize_text(args.content_type)
    text = stdin_text

    if input_format == "html":
        parser = _PipedHtmlParser()
        parser.feed(stdin_text)
        parser.close()
        text = parser.extracted_text()
        title = title or parser.title
        meta_description = meta_description or parser.meta_description
        links = _build_links(parser.links, base_url=requested_url, funder_type=args.funder_type)
        content_type = content_type or "text/html"
    else:
        text = normalize_whitespace(stdin_text)
        content_type = content_type or "text/plain"

    if not sanitize_text(text):
        raise ValueError("No readable text was found on stdin.")

    return IntelligencePageDocument(
        requested_url=requested_url,
        final_url=requested_url,
        normalized_url=requested_url,
        discovered_from_url=None,
        depth=args.depth,
        status_code=args.status_code,
        content_type=content_type,
        fetch_error=None,
        fetch_method="manual-input",
        title=title,
        meta_description=meta_description,
        text=text,
        links=links,
    )


def _context_from_args(args: argparse.Namespace, *, requested_url: str) -> IntelligenceFunderContext:
    homepage_url = _normalize_url(args.homepage_url) if args.homepage_url else _homepage_url(requested_url)
    return IntelligenceFunderContext(
        funder_name=args.funder_name,
        homepage_url=homepage_url,
        funder_type=args.funder_type,
        country_code=args.country_code,
    )


def _runtime_from_args(args: argparse.Namespace) -> IntelligenceRuntimeConfig:
    return IntelligenceRuntimeConfig(
        page_char_limit=args.page_char_limit,
        model=args.model,
        ollama_url=args.ollama_url,
        timeout=args.timeout,
        keep_alive=args.keep_alive,
        context_tokens=args.context_tokens,
    )


def _context_from_sitemap_args(args: argparse.Namespace) -> IntelligenceFunderContext:
    homepage_url = _normalize_url(args.homepage_url) if args.homepage_url else _homepage_url(args.sitemap_url)
    funder_name = sanitize_text(args.funder_name) or _default_funder_name_for_url(homepage_url)
    return IntelligenceFunderContext(
        funder_name=funder_name,
        homepage_url=homepage_url,
        funder_type=args.funder_type,
        country_code=args.country_code,
    )


def _selected_sitemap_entries(
    ranked: list[_SitemapEntry],
    *,
    context: IntelligenceFunderContext,
    runtime: IntelligenceRuntimeConfig,
    selection_limit: int,
    prompt_candidate_limit: int,
) -> tuple[list[_SitemapEntry], str, str | None, list[dict[str, object]]]:
    runtime_issues: list[dict[str, object]] = []
    if not ranked:
        return [], "none", "No in-scope sitemap URLs were found.", runtime_issues

    prompt = build_sitemap_url_selection_prompt(
        context,
        homepage_url=context.homepage_url,
        language_hint=language_hint_for_country(context.country_code),
        selection_limit=selection_limit,
        sitemap_entry_summaries=_sitemap_entry_summaries_for_gemma(ranked, limit=prompt_candidate_limit),
    )
    try:
        response = ollama_json(
            prompt,
            runtime.model,
            runtime.ollama_url,
            runtime.timeout,
            keep_alive=runtime.keep_alive,
            context_tokens=runtime.context_tokens,
        )
    except Exception as exc:
        runtime_issues.append(runtime_error_info(exc, stage="sitemap_url_selection"))
        return [], "gemma", None, runtime_issues

    entry_by_url = {entry.url: entry for entry in ranked}
    selected_entries: list[_SitemapEntry] = []
    for selected_url in _selected_sitemap_urls_from_gemma_response(response):
        if len(selected_entries) >= selection_limit:
            break
        entry = entry_by_url.get(selected_url)
        if entry is None or not _same_site(selected_url, context.homepage_url):
            continue
        selected_entries.append(
            _SitemapEntry(
                url=entry.url,
                score=max(entry.score, _SITEMAP_SELECTION_LIMIT),
                should_review=True,
                title=entry.title,
            )
        )
    return selected_entries, "gemma", sanitize_text(response.get("reason")), runtime_issues


def _run_sitemap_command(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    context = _context_from_sitemap_args(args)
    runtime = _runtime_from_args(args)
    hooks = _default_hooks()
    sitemap_hooks = IntelligenceHooks(
        fast_path_assessment=hooks.fast_path_assessment,
        language_hint_for_country=hooks.language_hint_for_country,
        page_needs_translation=hooks.page_needs_translation,
        translate_excerpt=hooks.translate_excerpt,
        should_confirm_opportunity_candidate=lambda _context, _document: True,
        should_confirm_profile_candidate=hooks.should_confirm_profile_candidate,
        should_retry_classification_with_short_prompt=hooks.should_retry_classification_with_short_prompt,
        classification_error_is_timeout=hooks.classification_error_is_timeout,
        normalize_url=hooks.normalize_url,
        normalize_opportunity_type_value=hooks.normalize_opportunity_type_value,
        has_extractable_funding_opportunity_evidence=hooks.has_extractable_funding_opportunity_evidence,
        postprocess_opportunity_assessment=hooks.postprocess_opportunity_assessment,
    )
    runtime_issues: list[dict[str, object]] = []

    try:
        _verify_ollama_ready(runtime)
    except Exception as exc:
        runtime_issues.append(runtime_error_info(exc, stage="ollama_preflight"))
        return {
            "sitemap_url": _normalize_url(args.sitemap_url),
            "homepage_url": context.homepage_url,
            "funder_name": context.funder_name,
            "selection_method": "none",
            "selection_reason": None,
            "summary": {
                "attempted_sitemaps": 0,
                "fetched_sitemaps": 0,
                "failed_sitemaps": 0,
                "child_sitemaps": 0,
                "url_entries": 0,
                "ranked_entries": 0,
                "selected_urls": 0,
                "reviewed_pages": 0,
            },
            "selected_urls": [],
            "top_ranked_urls": [],
            "page_assessments": [],
            "runtime_issues": runtime_issues,
        }, 1

    ranked, stats = _fetch_sitemap_entries(
        args.sitemap_url,
        homepage_url=context.homepage_url,
        timeout=args.timeout,
        funder_type=context.funder_type,
    )
    selected_entries, selection_method, selection_reason, selection_issues = _selected_sitemap_entries(
        ranked,
        context=context,
        runtime=runtime,
        selection_limit=args.selection_limit,
        prompt_candidate_limit=args.prompt_candidate_limit,
    )
    runtime_issues.extend(selection_issues)

    page_assessments: list[dict[str, object]] = []
    for entry in selected_entries[: args.review_limit]:
        try:
            document = _document_from_fetched_url(entry.url, funder_type=context.funder_type, timeout=args.timeout)
        except Exception as exc:
            error = runtime_error_info(exc, stage="page_fetch")
            runtime_issues.append(error)
            page_assessments.append({"url": entry.url, "title": entry.title or None, "score": entry.score, "error": error})
            continue

        assessment = classify_page_for_task(context, document, runtime, sitemap_hooks, rules=None, existing_profile=None)
        raw = assessment.get("raw") if isinstance(assessment, dict) else None
        runtime_error = raw.get("runtime_error") if isinstance(raw, dict) else None
        if isinstance(runtime_error, dict):
            runtime_issues.append(runtime_error)
        page_assessments.append(
            {
                "url": entry.url,
                "title": entry.title or document.title,
                "score": entry.score,
                "status_code": document.status_code,
                "content_type": document.content_type,
                "assessment": assessment,
            }
        )

    payload = {
        "sitemap_url": _normalize_url(args.sitemap_url),
        "homepage_url": context.homepage_url,
        "funder_name": context.funder_name,
        "selection_method": selection_method,
        "selection_reason": selection_reason,
        "summary": {
            "attempted_sitemaps": stats.attempted_sitemaps,
            "fetched_sitemaps": stats.fetched_sitemaps,
            "failed_sitemaps": stats.failed_sitemaps,
            "child_sitemaps": stats.child_sitemaps,
            "url_entries": stats.url_entries,
            "ranked_entries": len(ranked),
            "selected_urls": len(selected_entries),
            "reviewed_pages": len(page_assessments),
        },
        "selected_urls": [
            {"url": entry.url, "title": entry.title or None, "score": entry.score}
            for entry in selected_entries
        ],
        "top_ranked_urls": [
            {"url": entry.url, "title": entry.title or None, "score": entry.score, "should_review": entry.should_review}
            for entry in ranked[: args.selection_limit]
        ],
        "page_assessments": page_assessments,
        "runtime_issues": runtime_issues,
    }
    exit_code = 1 if runtime_issues and not page_assessments else 0
    return payload, exit_code


def _add_context_arguments(parser: argparse.ArgumentParser, *, default_funder_name: str | None) -> None:
    parser.add_argument("--homepage-url", help="Homepage URL for the funder context. Defaults to the origin of the input URL.")
    parser.add_argument("--funder-name", default=default_funder_name, help="Organization name for prompt context.")
    parser.add_argument("--funder-type", default="other", help="Funder type such as foundation, university, or government.")
    parser.add_argument("--country-code", help="Two-letter country code used for language hints, such as KE or ES.")


def _add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--page-char-limit", type=int, default=GEMMA_MAX_PROMPT_CHARS, help="Prompt page-text budget in characters.")
    parser.add_argument("--model", default="gemma4:e2b", help="Gemma/Ollama model name.")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/generate", help="Ollama generate endpoint URL.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout in seconds.")
    parser.add_argument("--keep-alive", default="30m", help="Ollama keep-alive value.")
    parser.add_argument("--context-tokens", type=int, default=8192, help="Minimum Ollama num_ctx; requests grow dynamically up to the fixed Gemma context ceiling.")


def _add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--url", default="https://example.org/input", help="Canonical URL to associate with the piped content.")
    _add_context_arguments(parser, default_funder_name="Piped Input")
    parser.add_argument("--stdin-format", choices=("auto", "html", "text"), default="auto", help="Interpret stdin as raw HTML, plain text, or auto-detect.")
    parser.add_argument("--title", help="Optional page title override.")
    parser.add_argument("--meta-description", help="Optional meta description override.")
    parser.add_argument("--depth", type=int, default=0, help="Synthetic crawl depth to associate with the page.")
    parser.add_argument("--status-code", type=int, default=200, help="Synthetic HTTP status code to associate with the page.")
    parser.add_argument("--content-type", help="Optional content type override.")
    _add_runtime_arguments(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="schola-gemma-runtime",
        description="Classify, extract, or review sitemap-discovered funding pages with Gemma/Ollama.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_parser = subparsers.add_parser("classify", help="Classify a page snapshot piped on stdin.")
    _add_shared_arguments(classify_parser)

    extract_parser = subparsers.add_parser("extract", help="Extract structured opportunities from content piped on stdin.")
    _add_shared_arguments(extract_parser)

    sitemap_parser = subparsers.add_parser(
        "sitemap",
        help="Fetch a live sitemap URL, select promising pages, and classify them. Requires Ollama to be running.",
    )
    sitemap_parser.add_argument("sitemap_url", help="Live sitemap XML URL to inspect.")
    _add_context_arguments(sitemap_parser, default_funder_name=None)
    sitemap_parser.add_argument("--selection-limit", type=int, default=_SITEMAP_SELECTION_LIMIT, help="Maximum sitemap URLs to keep after selection.")
    sitemap_parser.add_argument("--review-limit", type=int, default=_SITEMAP_PAGE_REVIEW_LIMIT, help="Maximum selected URLs to fetch and classify.")
    sitemap_parser.add_argument(
        "--prompt-candidate-limit",
        type=int,
        default=_SITEMAP_PROMPT_CANDIDATE_LIMIT,
        help="Maximum ranked sitemap entries to send to Gemma for sitemap URL selection.",
    )
    _add_runtime_arguments(sitemap_parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sitemap":
        payload, exit_code = _run_sitemap_command(args)
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return exit_code

    stdin_text = sys.stdin.read()
    if not sanitize_text(stdin_text):
        parser.error("No HTML or text content was received on stdin.")

    document = _document_from_input(args, stdin_text)
    context = _context_from_args(args, requested_url=document.final_url)
    runtime = _runtime_from_args(args)
    hooks = _default_hooks()

    exit_code = 0
    if args.command == "classify":
        payload: object = classify_page_for_task(context, document, runtime, hooks, rules=None, existing_profile=None)
    else:
        runtime_issues: list[dict[str, object]] = []
        try:
            opportunities = extract_manual_opportunities(
                context,
                document,
                runtime,
                hooks,
                on_runtime_issue=runtime_issues.append,
            )
            payload = {"opportunities": opportunities, "runtime_issues": runtime_issues}
        except Exception as exc:
            error = runtime_error_info(exc, stage="manual_extraction")
            if not runtime_issues:
                runtime_issues.append(error)
            payload = {"opportunities": [], "runtime_issues": runtime_issues}
            exit_code = 1

    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return exit_code


__all__ = ["build_parser", "main"]
