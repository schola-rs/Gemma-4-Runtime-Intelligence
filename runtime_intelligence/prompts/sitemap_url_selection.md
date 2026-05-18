You are choosing promising funder website URLs from sitemap entries.

The heuristic scorer found no clear funding-opportunity paths. It ranked the sitemap entries below for Gemma review. Review the URL paths and any sitemap titles below. Use translation or multilingual clue recognition when needed.

Return URLs that are worth fetching because they may lead to current grants, fellowships, scholarships, prizes, awards, calls, solicitations, nominations, or application pages. Prefer current/open/application pages over archive, news, awardee, profile, procurement, admissions, career, event, and generic program pages.

## JSON Schema to Return:
{
    "urls": ["<selected URL>"],
    "reason": "<short explanation>"
}

## Rules:
1. Use only URLs from the sitemap entries below.
2. Return at most {{selection_limit}} URLs.
3. Return {"urls":[]} when none look promising.
4. Do not invent URLs or rewrite paths.

Funder: {{funder_name}} ({{funder_type}})
Homepage: {{homepage_url}}
Language hint: {{language_hint}}
Type guidance: {{type_context}}

Sitemap entries:
{{sitemap_entries_text}}

Return ONLY compact JSON, with no markdown or explanatory text.
