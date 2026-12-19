from typing import Callable, Literal, Tuple
from collections import Counter
import re
import jiwer
from pydantic import BaseModel

from log_runs import Detection, MetricsCounts, Replacement
from terms import starts_like_term, strip_separators

# Finds "{Term Form|Base Term}"
TERM_PATTERN = re.compile(r"\{([^|]+)\|([^}]+)\}")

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
    detections: list[Detection] | None,
    replacements: list[Replacement],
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
    reference_base_terms = []
    known_reference_base_terms = []
    hidden_reference_base_terms = []
    counts = {
        f"{key}_{pool}": 0
        for key in ("terms", "hits", "form_hits")
        for pool in ("known", "hidden")
    }
    for match in match_terms(hypothesis, reference_terms):
        base_term = match.term.lower()
        pool = "hidden" if base_term in hidden_set else "known"
        reference_base_terms.append(base_term)
        if pool == "hidden":
            hidden_reference_base_terms.append(base_term)
        else:
            known_reference_base_terms.append(base_term)

        counts[f"terms_{pool}"] += 1
        if match.status in ("form_hit", "hit"):
            counts[f"hits_{pool}"] += 1
        if match.status == "form_hit":
            counts[f"form_hits_{pool}"] += 1

    det_counts: dict[str, int | None] = {
        "detected_known": None,
        "detected_hidden": None,
        "false_detections": None,
    }
    if detections is not None:
        detected_terms = resolve_base_terms(
            detections, [(form, term.lower()) for form, term in reference_terms]
        )
        det_counts["detected_known"] = count_matched(
            base_terms=detected_terms, references=known_reference_base_terms
        )
        det_counts["detected_hidden"] = count_matched(
            base_terms=detected_terms, references=hidden_reference_base_terms
        )
        det_counts["false_detections"] = (
            len(detections)
            - det_counts["detected_known"]
            - det_counts["detected_hidden"]
        )

    total_replacements = len(replacements)
    replaced_terms = [r.base_term for r in replacements]
    false_replacements = total_replacements - count_matched(
        base_terms=replaced_terms, references=reference_base_terms
    )

    return MetricsCounts(
        char_errors=char_errors,
        ref_chars=ref_chars,
        word_errors=word_errors,
        ref_words=ref_words,
        total_replacements=total_replacements,
        false_replacements=false_replacements,
        **det_counts,
        **counts,
    )


TermStatus = Literal["form_hit", "hit", "miss"]
DetectionStatus = Literal["detected", "missed", "false"]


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


class DetectionMatch(BaseModel):
    """One detection, or one reference term left undetected, with its status.

    `text` is the detected fragment of the variant's input text (None for
    "missed"), `term` the base term (lowercase for "missed", as counted from
    the reference), `replaced_to` the text the variant put in place of the
    detection (None when not replaced). See match_detections.
    """

    text: str | None
    status: DetectionStatus
    term: str | None
    replaced_to: str | None


def resolve_base_terms(
    detections: list[Detection], reference: list[Tuple[str, str]]
) -> list[str | None]:
    """Base term of every detection, guessing it by text when it is None.

    ``reference`` holds (form, term) pairs of one recording, as parse_reference
    returns them: ("mikroserwisów", "microservice").

    A detection without base_term (HerBERT found a term outside the
    dictionary) gets the first reference term that still has an unused
    occurrence and whose term OR spoken form its text starts like
    (starts_like_term, the same rule as term hits):
    "redisie" -> "redis" (by term), "mikroserwisów" -> "microservice" (by
    form, the term itself is English). Detections that already have a
    base_term use up their occurrences first, so a guess never takes an
    occurrence a named detection matches. No fitting term leaves None, which
    then counts as a false detection. Returned terms are lower case.

    Known risk: the prefix rule is loose ("kafle" fits "kafka" when Kafka is
    in the reference of the same recording).
    """
    remaining = Counter(term.lower() for _, term in reference)
    forms: dict[str, set[str]] = {}
    for form, term in reference:
        forms.setdefault(term.lower(), set()).add(form.lower())

    for d in detections:
        if d.base_term is not None and remaining[d.base_term.lower()]:
            remaining[d.base_term.lower()] -= 1

    def fits(text: str, term: str) -> bool:
        return starts_like_term(text, term) or any(
            starts_like_term(text, form) for form in forms[term]
        )

    resolved: list[str | None] = []
    for d in detections:
        if d.base_term is not None:
            resolved.append(d.base_term.lower())
            continue
        text = d.text.lower()
        guess = next(
            (term for term in remaining if remaining[term] and fits(text, term)),
            None,
        )
        if guess is not None:
            remaining[guess] -= 1
        resolved.append(guess)
    return resolved


def count_matched(base_terms: list[str | None], references: list[str]) -> int:
    """How many detected / replaced terms match references
    (including repeated reference terms)

    A None base term never matches, so it counts as a false detection. For
    detections, guess missing base terms first with resolve_base_terms.
    """
    det = Counter(t.lower() for t in base_terms if t is not None)
    ref = Counter(r.lower() for r in references)
    return sum(min(ref[d], det[d]) for d in det)


def match_detections(
    detections: list[Detection],
    replacements: list[Replacement],
    reference: list[Tuple[str, str]],
) -> list[DetectionMatch]:
    """Status of every detection and of every reference term left undetected.

    Debugging aid only: does not feed MetricsCounts, but uses the same rule
    as count_matched, so the number of "detected" entries equals
    detected_known + detected_hidden and the number of "false" entries equals
    false_detections.

    ``reference`` holds the (form, term) pairs of the recording, as
    parse_reference returns them. Detections without base_term get one guessed
    from their text first (resolve_base_terms, the same as in
    calculate_metrics).

    Matching is by base term per recording (case ignored), without positions:
    detection positions point at the variant's input text, not at the
    reference. For each base term the first detections, in input order, use up
    its occurrences in the reference:

    - detected: the term still had an unused occurrence in the reference
    - false: no occurrence left (term absent, or detected more times than said)
    - missed: an occurrence nobody used; ``text`` is None

    ``replaced_to`` is the ``r_to`` of the replacement at the same position as
    the detection (every replacement has one), None when it was not replaced.

    Order: detections in input order, then missed terms grouped by term, in
    order of their first occurrence in the reference.
    """
    replacement_position_index = {r.position: r.r_to for r in replacements}
    reference_counter = Counter(term.lower() for _, term in reference)
    base_terms = resolve_base_terms(detections, reference)
    result: list[DetectionMatch] = []

    for d, base_term in zip(detections, base_terms):
        d_match = DetectionMatch(
            replaced_to=replacement_position_index.get(d.position, None),
            status="false",
            term=d.base_term,
            text=d.text,
        )
        key = base_term.lower() if base_term is not None else None
        if key is not None and reference_counter[key]:
            d_match.status = "detected"
            result.append(d_match)
            reference_counter[key] -= 1
        else:
            result.append(d_match)

    for base_term, n in reference_counter.items():
        if n:
            for _ in range(n):
                result.append(
                    DetectionMatch(
                        replaced_to=None, status="missed", term=base_term, text=None
                    )
                )

    return result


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


def _is_inflected_term(text: str, form: str, term: str) -> bool:
    form = strip_separators(form)
    term = strip_separators(term)
    text = strip_separators(text)

    close_length = abs(len(text) - len(form)) <= 1 or abs(len(text) - len(term)) <= 1
    return starts_like_term(text, term) and close_length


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
