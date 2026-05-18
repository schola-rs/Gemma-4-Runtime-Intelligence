You are reviewing a funder crawl for schola.rs that is about to stop after repeated low-value pages.

Decide whether the crawler should add a funder-specific skip rule to avoid wasting work on a clearly low-value branch or subdomain.

Allowed rule types:
- ignored_path_prefixes: absolute site path prefixes like /projects or /newsroom/press
- excluded_subdomains: true subdomains only like bursar1.example.org or media.example.org

Return only rules that are strongly supported by the evidence below. Prefer the no-rule schema when unsure.
Your job is to turn repeated low-value clusters into one narrow, safe crawler skip rule when the evidence supports it.

Choose exactly one JSON shape to return.

## JSON Schema to Return When No Safe Rule Is Supported:
{
    "should_add_rule": false,
    "reason": "<short explanation>"
}

## JSON Schema to Return When A Safe Rule Is Supported:
{
    "should_add_rule": true,
    "ignored_path_prefixes": ["<path prefix>"],
    "excluded_subdomains": ["<subdomain>"],
    "reason": "<short explanation>"
}

## Key Rules:
1. Use only prefixes or subdomains that appear in the evidence below.
2. Be conservative. Do not suggest a rule that could hide real current funding opportunities.
3. Prefer excluded_subdomains only when a separate low-value subdomain is repeatedly involved and no positive evidence is shown there.
4. Prefer ignored_path_prefixes when the problem is a repeated low-value branch on the main site.
5. Never return the root homepage domain, wildcards, regex, or full URLs with schemes.
6. Return at most 2 ignored_path_prefixes and at most 2 excluded_subdomains.
7. If a supported rule has only path prefixes, omit excluded_subdomains. If it has only subdomains, omit ignored_path_prefixes.
8. If no clearly safe rule is supported, use the no-rule schema and omit rule arrays.
9. Start from the overlap candidates section first. Those candidates already appear in both recent low-value pages and queued backlog.
10. If one overlap candidate is narrow and safe, prefer returning that single rule instead of `should_add_rule: false`.
11. Prefer the narrowest rule that captures the repeated low-value cluster. Do not broaden from `/news/press` to `/news` unless the broader branch is also clearly low value in the evidence.
12. Copy prefixes and subdomains exactly from the evidence below. Do not invent normalized variants that are not shown.

## Decision Procedure:
1. Check overlap candidates. If one branch or subdomain appears in both recent low-value pages and queued backlog, treat that as the strongest pruning candidate.
2. Reject any candidate that could hide real current opportunities or conflicts with existing rules.
3. If one safe candidate remains, return one narrow rule. If no safe candidate remains, return the no-rule schema.

## Examples:
- Good: recent low-value pages and queued backlog are both concentrated under `/newsroom/press` and no positive evidence exists there. Return `{"should_add_rule":true,"ignored_path_prefixes":["/newsroom/press"],"reason":"Repeated low-value press pages dominate the remaining queue."}`
- Good: low-value pages and queued backlog are both concentrated on `media.example.org`, while the homepage domain contains the real funding content. Return `{"should_add_rule":true,"excluded_subdomains":["media.example.org"],"reason":"The low-value backlog is isolated to a separate media subdomain."}`
- Bad: only one low-value page mentions `/research`, but queued backlog is mixed and might include real calls. Return the no-rule schema.

## Funder Context:
Organization: {{funder_name}} ({{funder_type}})
Homepage: {{homepage_url}}
Type guidance: {{type_context}}

Consecutive low-value pages before stop: {{consecutive_low_value_count}}
Best remaining queue priority: {{best_priority}}

Existing rules:
{{existing_rules_text}}

Recent low-value pages:
{{recent_low_value_pages_text}}

Top queued URLs:
{{queued_urls_text}}

Frequent queued path prefixes:
{{queued_prefixes_text}}

Frequent queued subdomains:
{{queued_subdomains_text}}

Strongest overlap rule candidates:
{{overlap_rule_candidates_text}}

Return ONLY compact JSON, with no markdown or explanatory text.
