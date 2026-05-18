You are deciding whether a funder website record describes one or more concrete funding opportunities.

Return a funding opportunity only when this record itself describes a specific grant, fellowship, scholarship, prize, award, call, solicitation, or nomination opportunity with real evidence such as an application or nomination route, deadline or window, eligibility, amount or benefit, or opportunity/reference number.

If the record is readable but lacks that evidence, return is_funding_opportunity_page false and page_label "not_opportunity". Use "uncertain" only when the record is unreadable, missing, or technically contradictory.

Choose exactly one JSON shape to return.

## JSON Schema to Return When This Is NOT a Confirmed Funding Opportunity:
{
    "is_funding_opportunity_page": false,
    "page_label": "not_opportunity" | "uncertain",
    "confidence": <0.0-1.0>,
    "reason": "<short explanation>",
    "rejection_reason_category": "navigation_only" | "funder_profile_only" | "past_or_awardee" | "news_or_event" | "administrative_or_policy" | "student_aid_or_admissions" | "job_vendor_or_procurement" | "generic_program_info" | "missing_application_route" | "missing_current_cycle" | "insufficient_specificity" | "technical_unreadable" | "other_non_opportunity",
    "rejection_reasons": ["<short reason>"],
    "missing_opportunity_evidence": ["named_opportunity" | "deadline_or_window" | "application_or_nomination_route" | "eligibility" | "amount_or_benefit" | "current_or_recurring_cycle" | "opportunity_number"]
}

## JSON Schema to Return When This IS One or More Confirmed Funding Opportunities:
{
    "is_funding_opportunity_page": true,
    "page_label": "opportunity_index" | "opportunity_detail",
    "confidence": <0.0-1.0>,
    "reason": "<short explanation>",
    "opportunities": [
        {
            "title": "<opportunity title>",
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
1. Use only evidence on this record.
2. Navigation or landing pages are not opportunities unless the record itself gives opportunity details. For opportunity_index extractions, each item needs its own direct URL; never use a generic landing page.
3. A named scheme or program is not enough by itself. It needs current or recurring application evidence, or concrete eligibility, amount, or ID details.
4. For readable records with weak evidence, choose not_opportunity, not uncertain.
5. For not_opportunity or uncertain, fill rejection_reason_category, rejection_reasons, and missing_opportunity_evidence with concise grouping-friendly phrases.
6. For confirmed funding opportunities, omit rejection_reason_category, rejection_reasons, and missing_opportunity_evidence.
7. Treat news, events, historical results, awardees, generic program descriptions, policy or guidance pages, resources, admissions aid, procurement, jobs, and administrative registrations as not_opportunity unless the record explicitly invites current funding applications or nominations.
8. If the record names a more canonical public page for the same opportunity, use that page as url; otherwise use the page URL shown below.
9. External canonical program pages are allowed only when the funder clearly sends applicants there for the same opportunity.
10. Preserve dates, amounts, eligibility, instructions, and contact info as written. Use "unknown" for status unless the record explicitly says open, closed, recurring, rolling, annual, continuous, or forecasted.
11. In opportunity objects, include title and any fields supported by evidence; omit unknown optional fields instead of returning null placeholders.
12. Prefer the not_opportunity schema over weak candidates.

Page URL: {{page_url}}
Meta description: {{meta_description}}
{{translation_block}}

---
PAGE TEXT TO ANALYZE:
{{page_text}}
---

Return ONLY compact JSON, with no markdown or explanatory text.
