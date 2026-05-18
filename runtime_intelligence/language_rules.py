from __future__ import annotations

"""Language and locale heuristics for runtime intelligence."""


COUNTRY_LANGUAGE_HINTS = {
    "ar": "Spanish",
    "at": "German",
    "be": "French",
    "br": "Portuguese",
    "ca": "French",
    "ch": "German",
    "cl": "Spanish",
    "cn": "Chinese",
    "co": "Spanish",
    "cz": "Czech",
    "de": "German",
    "dk": "Danish",
    "el": "Greek",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "gb": "English",
    "gr": "Greek",
    "hu": "Hungarian",
    "ie": "English",
    "it": "Italian",
    "jp": "Japanese",
    "kr": "Korean",
    "lk": "English",
    "mx": "Spanish",
    "nl": "Dutch",
    "no": "Norwegian",
    "nz": "English",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "se": "Swedish",
    "tr": "Turkish",
    "ua": "Ukrainian",
    "us": "English",
    "za": "English",
}

LANGUAGE_NAME_CODES = {
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hungarian": "hu",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "norwegian": "no",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "turkish": "tr",
    "ukrainian": "uk",
}

SUPPORTED_LANGUAGE_CODES = frozenset(LANGUAGE_NAME_CODES.values()) | {"ar", "et", "hr", "is", "lt", "lv", "sk", "sl"}
LANGUAGE_QUERY_PARAMS = {"hl", "lang", "language", "locale", "lng", "ui_locales"}


__all__ = [
    "COUNTRY_LANGUAGE_HINTS",
    "LANGUAGE_NAME_CODES",
    "LANGUAGE_QUERY_PARAMS",
    "SUPPORTED_LANGUAGE_CODES",
]