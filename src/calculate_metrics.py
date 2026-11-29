from typing import Callable, Literal, Tuple
import re
import jiwer
from pydantic import BaseModel

from log_runs import MetricsCounts

# Finds "{Term Form|Base Term}"
TERM_PATTERN = re.compile(r"\{([^|]+)\|([^}]+)\}")
INFLICTED_TERM_PATTERN = re.compile(r"[/\-'.]")

cer_wer_normalizer = jiwer.Compose(
    [
        jiwer.SubstituteRegexes({r"\b\w+-(?!\w)\s*": ""}),
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveSpecificWords(["yyy", "eee", "mmm", "e", "y"]),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
)


def calculate_metrics(
    hypothesis: str,
    parsed_reference_text: str,
    reference_terms: list[Tuple[str, str]],
    hidden_terms: list[str],
) -> MetricsCounts:
    cer_wer_normalized_reference = normalize_for_cer_wer(parsed_reference_text)
    cer_wer_normalized_hypothesis = normalize_for_cer_wer(hypothesis)

    c_stat = jiwer.process_characters(
        cer_wer_normalized_reference,
        cer_wer_normalized_hypothesis,
    )
    w_stat = jiwer.process_words(
        cer_wer_normalized_reference,
        cer_wer_normalized_hypothesis,
    )

    char_errors = c_stat.substitutions + c_stat.deletions + c_stat.insertions
    ref_chars = c_stat.deletions + c_stat.hits + c_stat.substitutions

    word_errors = w_stat.substitutions + w_stat.deletions + w_stat.insertions
    ref_words = w_stat.deletions + w_stat.hits + w_stat.substitutions

    hidden_set = {term.lower() for term in hidden_terms}
    counts = {
        f"{key}_{pool}": 0
        for key in ("terms", "hits", "form_hits")
        for pool in ("known", "hidden")
    }
    for match in match_terms(hypothesis, reference_terms):
        pool = "hidden" if match.term.lower() in hidden_set else "known"
        counts[f"terms_{pool}"] += 1
        if match.status in ("form_hit", "hit"):
            counts[f"hits_{pool}"] += 1
        if match.status == "form_hit":
            counts[f"form_hits_{pool}"] += 1

    return MetricsCounts(
        char_errors=char_errors,
        ref_chars=ref_chars,
        word_errors=word_errors,
        ref_words=ref_words,
        # TODO: count after variant 3 (needs the replacements from ReplaceArtifact)
        false_replacements=0,
        **counts,
    )


TermStatus = Literal["form_hit", "hit", "miss"]


class TermMatch(BaseModel):
    """How one {form|term} pair from the reference was found in the hypothesis.

    `form` and `term` as written in the reference; `matched` is the normalized
    hypothesis fragment that was matched (None for a miss), `word_index` the
    index of its first word in normalize_for_terms(hypothesis).split().
    """

    form: str
    term: str
    status: TermStatus
    matched: str | None = None
    word_index: int | None = None


def match_terms(
    hypothesis: str, reference_terms: list[Tuple[str, str]]
) -> list[TermMatch]:
    """Match of every (form, term) pair from the reference, in the same order.

    Both sides go through normalize_for_terms and are compared on windows of
    hypothesis words, as many words as the form has (multi-word terms).

    - form_hit: a window equals the form exactly (also counts as a hit)
    - hit: the term is recognised in another inflection: the window starts with
      term_prefix(term) and its length differs by at most 1 from the form or
      from the term ("na kubernetes" for {Kubernetesach|Kubernetes})
    - miss: neither

    Every hypothesis word can be used by one reference term only, so a term
    said 3 times and written correctly twice gives 2 hits. Exact forms are
    matched first, for all pairs, so a looser hit never takes a word that
    another pair would match exactly.
    """
    words = normalize_for_terms(hypothesis).split()
    pairs = [
        (normalize_for_terms(form), normalize_for_terms(term))
        for form, term in reference_terms
    ]
    matches = [
        TermMatch(form=form, term=term, status="miss") for form, term in reference_terms
    ]
    used: set[int] = set()

    def find_window(n: int, accepts: Callable[[str], bool]) -> range | None:
        for start in range(len(words) - n + 1):
            window = range(start, start + n)
            if used.isdisjoint(window) and accepts(" ".join(words[start : start + n])):
                return window
        return None

    for exact in (True, False):
        for i, (form, term) in enumerate(pairs):
            if matches[i].status != "miss":
                continue
            if exact:
                window = find_window(len(form.split()), lambda text: text == form)
            else:
                window = find_window(
                    len(form.split()),
                    lambda text: _is_inflected_term(text, form, term),
                )
            if window is not None:
                used.update(window)
                matches[i].status = "form_hit" if exact else "hit"
                matches[i].matched = " ".join(words[window.start : window.stop])
                matches[i].word_index = window.start

    return matches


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


def _is_inflected_term(text: str, form: str, term: str) -> bool:
    text = INFLICTED_TERM_PATTERN.sub("", text)
    form = INFLICTED_TERM_PATTERN.sub("", form)
    term = INFLICTED_TERM_PATTERN.sub("", term)

    close_length = abs(len(text) - len(form)) <= 1 or abs(len(text) - len(term)) <= 1
    return text.startswith(term_prefix(term)) and close_length


def parse_reference(text: str) -> Tuple[str, list[Tuple[str, str]]]:
    """Turns
    '{Term Form|Term Base}'

    into:

    ``[('Term Form', 'Term Base')]``
    """
    terms = TERM_PATTERN.findall(text)
    final_text = TERM_PATTERN.sub(r"\1", text).strip()
    return (final_text, terms)


def normalize_for_cer_wer(text: str) -> str:
    return str(cer_wer_normalizer(text))


def normalize_for_terms(text: str) -> str:
    return re.sub(r'\.{3}|[,?!()\[\]{}"\'„”«»]|\.(?=\s|$)', "", text.lower().strip())
