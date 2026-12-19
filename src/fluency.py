"""Fluency statistics of one answer, computed from Whisper word timestamps."""

from collections.abc import Sequence
from statistics import median

from faster_whisper.transcribe import Word
from pydantic import BaseModel, Field

from report import FluencyStats


class FluencyParams(BaseModel):
    """Thresholds of the hesitation rule (tuned on dev only).

    - min_gap_s: a gap between words of at least this many seconds is a hesitation
    - min_stretch: a word at least this many times longer than expected is a
      hesitation. 4.5 instead of TS's 6: runs v1/v2 have no initial_prompt, so
      Whisper writes fewer fillers and adds their time to the next word; with 6
      the rule undercounted on every dev recording (MAE 2.92, bias -2.92 per
      min). Below 4 it overcounts sharply (3.5: bias +2.3)
    - long_pause_s: a gap longer than this many seconds is a long pause
    - fillers: filler words written by Whisper; their stretched variants
      (e.g. "yyyy") count too
    """

    min_gap_s: float = Field(default=0.4, gt=0)
    min_stretch: float = Field(default=4.5, gt=1)
    long_pause_s: float = Field(default=2.0, gt=0)
    fillers: set[str] = Field(default_factory=lambda: {"yyy", "eee", "mmm"})


def zero_stats() -> FluencyStats:
    """Return statistics of an answer with no speech."""
    return FluencyStats(
        duration_s=0.0,
        words_per_min=0.0,
        hesitations_per_min=0.0,
        hesitation_time_ratio=0.0,
        long_pauses=0,
    )


def clean(text: str) -> str:
    """Return `text` in lower case with letters only (" Jeśli," -> "jeśli")."""
    return "".join(char for char in text.lower() if char.isalpha())


def letter_count(text: str) -> int:
    """Return the number of letters in `text`."""
    return len(clean(text))


def is_filler(text: str, params: FluencyParams) -> bool:
    """Return True for a filler or its stretched variant ("yyyy", "Eee.")."""
    word = clean(text)
    filler_letters = {filler[0] for filler in params.fillers if filler}

    return word in params.fillers or (
        len(word) >= 2 and word[0] in filler_letters and len(set(word)) == 1
    )


def seconds_per_letter(words: Sequence[Word], params: FluencyParams) -> float:
    """Return the median seconds per letter of the speaker in this answer.

    Fillers and words without letters are skipped. Returns 0.0 when no word
    is left, so no word counts as stretched.
    """
    ratios = []

    for w in words:
        letters = letter_count(w.word)
        word_time = w.end - w.start

        if letters == 0 or word_time <= 0 or is_filler(w.word, params):
            continue

        ratios.append(word_time / letters)

    return median(ratios) if ratios else 0.0


def compute_fluency(
    words: Sequence[Word], params: FluencyParams | None = None
) -> FluencyStats:
    """Compute fluency statistics of one answer from its timed words.

    Words must be in chronological order. A word is one hesitation event when
    the gap before it is at least `min_gap_s`, it is stretched at least
    `min_stretch` times, or it is a filler. Hesitation time is the gap (when it
    counts) plus the excess time of a stretched word, or the whole filler.

    An empty list or a non-positive duration gives all-zero statistics.
    """
    if params is None:
        params = FluencyParams()

    if not words:
        return zero_stats()

    duration = words[-1].end - words[0].start

    if duration <= 0:
        return zero_stats()

    tempo = seconds_per_letter(words, params)

    hesitations = 0
    hesitation_time = 0.0
    long_pauses = 0
    spoken_words = 0

    for i, w in enumerate(words):
        gap = max(0.0, w.start - words[i - 1].end) if i > 0 else 0.0
        word_time = max(0.0, w.end - w.start)
        letters = letter_count(w.word)

        if gap > params.long_pause_s:
            long_pauses += 1

        long_gap = gap >= params.min_gap_s
        filler = is_filler(w.word, params)

        if filler:
            stretched = False
            excess = word_time
        else:
            spoken_words += 1
            expected = letters * tempo
            stretch = word_time / expected if expected > 0 else 0.0
            stretched = stretch >= params.min_stretch
            excess = word_time - expected if stretched else 0.0

        if long_gap or stretched or filler:
            hesitations += 1
            hesitation_time += (gap if long_gap else 0.0) + excess

    minutes = duration / 60

    return FluencyStats(
        duration_s=duration,
        words_per_min=spoken_words / minutes,
        hesitations_per_min=hesitations / minutes,
        hesitation_time_ratio=min(hesitation_time / duration, 1.0),
        long_pauses=long_pauses,
    )
