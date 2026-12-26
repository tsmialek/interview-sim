from typing import Iterator, Protocol
from faster_whisper.tokenizer import Tokenizer as WhisperTokenizer
import re
from rapidfuzz import fuzz
from rapidfuzz.process import extractOne

from log_runs import (
    Detection,
    TranscribeArtifact,
    Replacement,
    WhisperConfig,
    SlmConfig,
    DictionaryConfig,
)
from faster_whisper import WhisperModel
import pandas as pd
from pathlib import Path
import time

from terms import starts_like_term, strip_separators


def transcribe(
    whisper_model: WhisperModel, whisper_conf: WhisperConfig, audio_path: Path | str
) -> TranscribeArtifact:
    start = time.perf_counter()
    segments, info = whisper_model.transcribe(
        audio=str(audio_path), **whisper_conf.get_transcribe_args()
    )

    rec_id = Path(audio_path).stem

    words = []
    text_parts = []
    for seg in segments:
        text_parts.append(seg.text.strip())
        if seg.words:
            words.extend(seg.words)

    whisper_text = " ".join(text_parts)
    final_text = whisper_text
    duration_s = time.perf_counter() - start

    return TranscribeArtifact(
        rec_id=rec_id,
        final_text=final_text,
        words=words,
        transcribe_s=duration_s,
    )


def build_hotwords(dictionary: pd.DataFrame) -> list[str]:
    """Return dictionary terms in CSV order, to be passed as Whisper hotwords.

    Expects a dictionary with hidden terms already removed
    (ProjectRepository.get_dictionary does that). Terms are stripped;
    empty terms and duplicates are skipped.
    """

    terms = dictionary["term"].str.strip().tolist()
    seen = set()
    hotwords = []

    for term in terms:
        if not term or term in seen:
            continue
        hotwords.append(term)
        seen.add(term)
    return hotwords


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...


def count_hotword_tokens(hotwords: list[str], tokenizer: Tokenizer) -> int:
    """Return the number of tokens Whisper sees for `hotwords`.

    Encodes the list exactly like faster-whisper: terms joined with spaces
    (WhisperConfig.get_transcribe_args) and a leading space (get_prompt).
    """
    text = " " + " ".join(hotwords)
    tokens = tokenizer.encode(text)
    return len(tokens)


def get_dropped_hotwords(
    hotwords: list[str],
    tokenizer: Tokenizer,
    max_length: int = 448,
) -> list[str]:
    """Return the hotwords that faster-whisper cuts off from the prompt.

    get_prompt keeps at most max_length // 2 - 1 hotword tokens (223 for
    Whisper, whose max_length is 448). The first returned term may be cut
    partially; all later ones are dropped entirely. An empty list means
    the whole list fits.
    """
    limit = max_length // 2 - 1
    for i in range(len(hotwords)):
        prefix = hotwords[: i + 1]
        if count_hotword_tokens(prefix, tokenizer) > limit:
            return hotwords[i:]
    return []


def ensure_hotwords_fit(
    hotwords: list[str] | str | None,
    tokenizer: Tokenizer,
    max_length: int = 448,
) -> None:
    """Raise ValueError if faster-whisper would cut any hotwords from the prompt.

    None or empty hotwords pass. A str is checked as one block, so the error
    says that something is cut, not which terms.
    """
    if not hotwords:
        return
    if isinstance(hotwords, str):
        hotwords = [hotwords]
    dropped = get_dropped_hotwords(hotwords, tokenizer, max_length)
    if dropped:
        raise ValueError(
            f"{len(dropped)} hotwords would be cut by faster-whisper: {dropped}"
        )



def load_whisper_model(config: WhisperConfig) -> WhisperModel:
    """Load Whisper and check that ``config.hotwords`` fit in its prompt.

    Shared by the experiment runners and the end-to-end pipeline. Raises
    ValueError (from ensure_hotwords_fit) when hotwords would be cut.
    """
    model = WhisperModel(
        config.model, device=config.device, compute_type=config.compute_type
    )
    tokenizer = WhisperTokenizer(
        model.hf_tokenizer,
        model.model.is_multilingual,
        task="transcribe",
        language=config.language,
    )
    ensure_hotwords_fit(config.hotwords, tokenizer, model.max_length)
    return model

# Every correction step only PROPOSES replacements (list[Replacement]).
# apply_replacements is the only function that changes the text.
# None of these functions read files or know about run_id / RunRepository.

WORD_PATTERN = r"\w+(?:[-'/]\w+)*"


def build_alias_index(
    dictionary: pd.DataFrame,
) -> dict[int, tuple[list[str], list[str]]]:
    """Group lowercased aliases by word count, with their term at the same index.

    Words are counted with WORD_PATTERN, the same way find_dictionary_detections
    splits the text, so "e-commerce'owy" counts as one word.
    """
    index = {}

    for term, aliases in zip(dictionary["term"], dictionary["aliases"]):
        for alias in aliases:
            alias = " ".join(alias.lower().split())

            n = len(re.findall(WORD_PATTERN, alias))

            if n == 0:
                continue

            if n not in index:
                index[n] = ([], [])

            index[n][0].append(alias)
            index[n][1].append(term)

    return index


MAX_ENDING_LENGTH = 4
MIN_FUZZY_LENGTH = 5


def build_term_index(dictionary: pd.DataFrame) -> dict[int, list[str]]:
    """Group terms by word count, counted with WORD_PATTERN like the text."""
    index: dict[int, list[str]] = {}
    for term in dictionary["term"]:
        n = len(re.findall(WORD_PATTERN, term))
        if n:
            index.setdefault(n, []).append(term)
    return index


def iter_windows(
    text: str, words: list[tuple[int, int]], n: int, used: set[int]
) -> Iterator[tuple[int, int, int]]:
    """Yield (i, start, end) of every n-word window that can still be matched.

    i is the index of the first word in `words`, start/end are character
    indices in `text`. A window is skipped when one of its words is in `used`
    or when its words are separated by anything but whitespace ("Jira, Docker").
    `used` is checked at every step, so words used while iterating are skipped.
    """
    for i in range(len(words) - n + 1):
        if not used.isdisjoint(range(i, i + n)):
            continue
        if any(
            not text[words[j][1] : words[j + 1][0]].isspace()
            for j in range(i, i + n - 1)
        ):
            continue
        yield i, words[i][0], words[i + n - 1][1]


def looks_like_term(fragment: str, term: str, strict: bool = False) -> bool:
    """True when `fragment` is `term` in some inflected form ("Kubernetesie").

    Starts like the term (terms.starts_like_term) and is at most 1 character
    shorter or MAX_ENDING_LENGTH characters longer, separators not counted.

    strict=True (detection only) keeps one more character of 5-character terms
    ("stack" -> "stac"), so "stałych" or "staramy" are not taken for "stack".
    Detection checks every word against every term, so a 3-character prefix hits
    ordinary Polish words; the metric only checks terms from the reference.
    """
    fragment = strip_separators(fragment.lower())
    term = strip_separators(term.lower())
    length_diff = len(fragment) - len(term)
    if not -1 <= length_diff <= MAX_ENDING_LENGTH:
        return False
    if strict and len(term) == 5:
        return fragment.startswith(term[:-1])
    return starts_like_term(fragment, term)


def find_dictionary_detections(
    text: str, dictionary: pd.DataFrame, rapidfuzz_threshold: float
) -> list[Detection]:
    """Variant 3: find every dictionary term in `text`, written correctly or not.

    Two passes, each over windows of 1-4 words, longest first ("pull request"
    wins over "request"); every word is used by at most one detection:
    1. the window looks like a term of the same word count (looks_like_term,
       strict prefix),
    2. on the words left: the window has at least MIN_FUZZY_LENGTH characters
       and matches an alias with fuzz.ratio >= rapidfuzz_threshold (0-100).
    `dictionary` must already be without hidden terms.

    Returns detections sorted by position; position is the character index of
    the fragment in `text`, so text[position:position + len(d.text)] == d.text.
    """
    alias_index = build_alias_index(dictionary)
    term_index = build_term_index(dictionary)
    words = [(match.start(), match.end()) for match in re.finditer(WORD_PATTERN, text)]
    used: set[int] = set()
    detections: list[Detection] = []

    def detect(i: int, n: int, start: int, end: int, term: str) -> None:
        used.update(range(i, i + n))
        detections.append(
            Detection(
                text=text[start:end],
                position=start,
                base_term=term,
                source="dictionary",
            )
        )

    for n in sorted(term_index, reverse=True):
        for i, start, end in iter_windows(text, words, n, used):
            candidate = " ".join(text[start:end].lower().split())
            term = next(
                (
                    t
                    for t in term_index[n]
                    if looks_like_term(candidate, t, strict=True)
                ),
                None,
            )
            if term is not None:
                detect(i, n, start, end, term)

    for n in sorted(alias_index, reverse=True):
        aliases, alias_terms = alias_index[n]
        for i, start, end in iter_windows(text, words, n, used):
            candidate = " ".join(text[start:end].lower().split())
            if len(candidate) < MIN_FUZZY_LENGTH:
                continue
            match = extractOne(
                candidate, aliases, scorer=fuzz.ratio, score_cutoff=rapidfuzz_threshold
            )
            if match is not None:
                detect(i, n, start, end, alias_terms[match[2]])

    return sorted(detections, key=lambda detection: detection.position)


def build_dictionary_replacements(detections: list[Detection]) -> list[Replacement]:
    """Variant 3: replacements for detections that are not the term in some form.

    A detection that starts like its term ("Kubernetesie", "brancza",
    "RAG-owego") is left as it is: replacing it with the canonical term would
    break a correct inflection or derived word. Only the stem is checked, with
    no length limit and the loose prefix, so a correct form found by alias
    ("Kafce", "supportowych") stays. The others ("dżirze") get r_to = base_term.
    """
    replacements = [
        Replacement(
            r_from=detection.text,
            r_to=detection.base_term,
            base_term=detection.base_term,
            position=detection.position,
            source="dictionary",
        )
        for detection in detections
        if detection.base_term
        and detection.source == "dictionary"
        and not starts_like_term(detection.text.lower(), detection.base_term.lower())
    ]
    return sorted(replacements, key=lambda replacement: replacement.position)


class SlmClient(Protocol):
    """Minimal interface to the local SLM, so tests can pass a fake client.

    A real implementation wraps ollama.chat(model=..., format=schema, options=...)
    and returns the raw response text (expected to be JSON matching `schema`).
    """

    def chat(self, system: str, user: str, schema: dict) -> str: ...


def find_slm_replacements(
    text: str,
    candidates: list[Replacement] | None,
    config: SlmConfig,
    client: SlmClient,
) -> list[Replacement]:
    """Variant 4 Ask the SLM for replacements, with Polish inflection.

    - candidates=None: the SLM sees the whole `text` and returns a JSON list of
      replacements (approach 1).
    - candidates given: the SLM gets each marked fragment (r_from at position) with
      its sentence and returns only the correct spelling for it (approach 2). Today
      the candidates come from the dictionary, in variant 5 from HerBERT.
    Returns RAW proposals with source="slm"; validation is done by
    validate_slm_replacements.
    """
    raise NotImplementedError


def validate_slm_replacements(
    text: str,
    proposals: list[Replacement],
) -> tuple[list[Replacement], list[Replacement]]:
    """Split SLM proposals into (accepted, rejected).

    Rules (poc-etap1-ustalenia.md, "Słownik i podmiana"):
    - text[position:position + len(r_from)] == r_from
    - r_to starts with base_term without its last 2 characters
      (Jira -> Jirze, Kafka -> Kafce); terms of up to 4 characters must appear
      in full (AWS -> AWS-ie)
    """
    raise NotImplementedError


def apply_replacements(text: str, replacements: list[Replacement]) -> str:
    """Return `text` with every replacement applied.

    Everything outside the replaced fragments stays byte-for-byte unchanged.
    Replacements are applied from the highest position down, so earlier
    positions stay valid; the order of the input list does not matter.

    Raises ValueError before applying anything if `r_from` is not found
    in `text` at `position`, or if two replacements overlap (touching ones
    are fine). Resolving conflicts belongs to the step that proposes the
    replacements, so it can report the dropped ones in ReplaceArtifact.rejected.
    """

    ordered = sorted(replacements, key=lambda r: r.position)

    for r in ordered:
        end = r.position + len(r.r_from)

        if r.position < 0 or end > len(text):
            raise ValueError(f"Invalid replacement position: {r.position}")

        if text[r.position : end] != r.r_from:
            raise ValueError(f"Expected {r.r_from!r} at position {r.position}")

    for prev, nxt in zip(ordered, ordered[1:]):
        prev_end = prev.position + len(prev.r_from)

        if nxt.position < prev_end:
            raise ValueError(
                f"Overlapping replacements at " f"{prev.position} and {nxt.position}"
            )

    for r in reversed(ordered):
        start = r.position
        end = start + len(r.r_from)

        text = text[:start] + r.r_to + text[end:]

    return text
