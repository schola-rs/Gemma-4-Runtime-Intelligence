You are extracting structured funding opportunity data.

Extract only the concrete opportunities explicitly described on this record. If the page describes one opportunity, return it even if some fields are missing. If it clearly describes multiple distinct opportunities, return each one separately. If the record does not clearly describe a concrete opportunity, return {"opportunities":[]}.

## JSON Schema to Return:
{
    "opportunities": [
        {
            "title": "<opportunity title>",
            "type": "grant" | "scholarship" | "fellowship" | "travel" | "honor/prize" | "other",
            "url": "<public opportunity URL>",
            "summary": "<1-2 sentence summary>",
            "status": "open" | "recurring" | "closed" | "unknown",
            "due_date": "YYYY-MM-DD",
            "open_date": "YYYY-MM-DD",
            "deadline_text": "<raw deadline text>",
            "amount_text": "<amount as written>",
            "amount_min": <number>,
            "amount_max": <number>,
            "currency": "<currency code>",
            "eligibility_text": "<eligibility summary>",
            "eligibility_requirements": "<structured requirements>",
            "application_text": "<application instructions>",
            "application_url": "<application URL>",
            "opportunity_number": "<reference number>",
            "contact_info": "<contact email or phone>",
            "location_text": "<geographic requirements>"
        }
    ]
}

## Key Rules:
1. Extract only opportunities explicitly described on this record. Do not infer an opportunity from hidden pipeline state or prior steps.
2. Use one of the enumerated type values. Prefer "other" instead of inventing a new type label.
3. If the record is a detail page and no separate opportunity URL is stated, you may use the page URL itself.
4. If the record names a more canonical public page for the same opportunity, use that page as url; otherwise use the page URL shown below.
5. Preserve dates, amounts, eligibility, instructions, opportunity numbers, and contact info as accurately as possible.
6. Include title and any fields supported by evidence; omit unknown optional fields instead of returning null placeholders. Do not invent values.
7. External canonical program pages are allowed only when the funder clearly points applicants there for the same opportunity.

Page URL: {{page_url}}
Meta description: {{meta_description}}
{{translation_block}}

---
PAGE TEXT TO ANALYZE:
{{page_text}}
---

Return ONLY compact JSON, with no markdown or explanatory text.
