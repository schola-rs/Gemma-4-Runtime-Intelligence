from __future__ import annotations

"""Minimal funder-type prompt context used by the runtime package."""


PROMPT_CONTEXT_BY_TYPE = {
    "foundation": "This is a foundation or philanthropic organization focused on grantmaking.",
    "university": "This is a university or academic institution. Look for research funding, fellowships, scholarships, and postdoc opportunities in addition to grants.",
    "government": "This is a government agency. Look for grants, solicitations, RFPs, and funding announcements.",
    "corporate": "This is a corporation. Look for grants, scholarships, corporate giving programs, and community investments.",
    "nonprofit": "This is a nonprofit organization. Look for grants, funding opportunities, and programs.",
}


def get_prompt_context(funder_type: str) -> str:
    return PROMPT_CONTEXT_BY_TYPE.get(funder_type, "")


__all__ = ["get_prompt_context"]