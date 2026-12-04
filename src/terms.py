import re

SEPARATOR_PATTERN = re.compile(r"[/\-'.]")


def term_prefix(term: str) -> str:
    """Part of the term every inflected form starts with.

    Terms of up to 3 characters must appear in full (AWS -> AWS-ie),
    terms of 4 characters lose their last character.
    Longer terms lose their last 2 characters (Jira -> Jirze, Kafka -> Kafce). Same rule as
    validate_slm_replacements.
    """
    if len(term) <= 3:
        return term
    elif len(term) == 4:
        return term[:-1]
    else:
        return term[:-2]


def strip_separators(text: str) -> str:
    return SEPARATOR_PATTERN.sub("", text)


def starts_like_term(text: str, term: str) -> bool:
    return strip_separators(text).startswith(term_prefix(strip_separators(term)))
