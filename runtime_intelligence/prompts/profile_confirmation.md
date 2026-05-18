You are deciding whether a candidate page improves funder profile data.

Compare the page with the existing profile. Return profile fields only when the page adds, corrects, or materially sharpens the funder's mission, what they fund, who they support, or geographic focus. Do not invent facts. Do not extract funding opportunities here.

Choose exactly one JSON shape to return.

## JSON Schema to Return When The Page Does NOT Improve The Profile:
{
    "enhances_profile": false,
    "confidence": <0.0-1.0>,
    "reason": "<short explanation>"
}

## JSON Schema to Return When The Page DOES Improve The Profile:
{
    "enhances_profile": true,
    "confidence": <0.0-1.0>,
    "reason": "<short explanation>",
    "funder_profile": {
        "short_description": "<1-2 sentence factual description>",
        "mission": "<mission summary>",
        "what_they_fund": "<funding areas or priorities>",
        "who_they_support": "<supported people or entities>",
        "geographic_focus": "<geographic scope>"
    }
}

## Rules:
1. Set enhances_profile to true only when the page contains profile facts that are missing, more specific, or more current than the existing profile.
2. In funder_profile, include only fields the page improves; omit unchanged or unknown fields instead of returning null placeholders.
3. Ignore navigation, boilerplate, cookie text, news, careers, events, and opportunity application details.
4. Keep profile text concise, factual, and non-marketing.
5. If the page does not improve the profile, use the no-improvement schema and omit funder_profile.

## Funder Context:
Organization: {{funder_name}} ({{funder_type}})
Homepage: {{homepage_url}}
Type guidance: {{type_context}}

Existing profile data:
{{current_profile_json}}

Candidate page URL: {{page_url}}
Candidate page title: {{page_title}}
Candidate meta description: {{meta_description}}
{{translation_block}}---
CANDIDATE PAGE TEXT:
{{page_text}}
---

Return ONLY compact JSON, with no markdown or explanatory text.
