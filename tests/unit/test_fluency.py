import pytest
from faster_whisper.transcribe import Word

from fluency import (
    FluencyParams,
    clean,
    compute_fluency,
    is_filler,
    zero_stats,
)
from report import FluencyStats

# Binary-exact values (multiples of 1/16), so sums of timestamps have no
# rounding errors and threshold checks do not pass or fail by accident.
NORMAL = 0.375  # "kot": 3 letters x 0.125 s per letter
SMALL_GAP = 0.0625  # ordinary gap, below the 0.4 s threshold


def timed_words(spec: list[tuple[str, float, float]]) -> list[Word]:
    """Build words from (text, gap_before, duration), one after another."""
    words = []
    t = 0.0

    for text, gap, dur in spec:
        start = t + gap
        end = start + dur
        words.append(Word(start=start, end=end, word=" " + text, probability=1.0))
        t = end

    return words


def normal(n: int) -> list[tuple[str, float, float]]:
    """Return a spec of `n` words spoken at the normal rate."""
    return [("kot", SMALL_GAP, NORMAL)] * n


def hesitation_count(stats: FluencyStats) -> int:
    """Convert hesitations per minute back to the number of hesitations."""
    return round(stats.hesitations_per_min * stats.duration_s / 60)


# ---------- acceptance criteria ----------


def test_gap_of_half_second_is_one_hesitation():
    spec = normal(5) + [("kot", 0.5, NORMAL)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert hesitation_count(stats) == 1
    assert stats.long_pauses == 0


def test_word_stretched_without_gap_is_one_hesitation():
    spec = normal(5) + [("kot", SMALL_GAP, NORMAL * 7)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert hesitation_count(stats) == 1
    assert stats.long_pauses == 0


def test_gap_of_two_and_half_seconds_is_one_hesitation_and_one_long_pause():
    spec = normal(5) + [("kot", 2.5, NORMAL)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert hesitation_count(stats) == 1
    assert stats.long_pauses == 1


def test_no_gaps_or_stretches_gives_zero():
    stats = compute_fluency(timed_words(normal(10)))

    assert hesitation_count(stats) == 0
    assert stats.hesitations_per_min == 0
    assert stats.hesitation_time_ratio == 0
    assert stats.long_pauses == 0


def test_empty_words_give_zero_stats():
    assert compute_fluency([]) == zero_stats()


# ---------- duration and speech rate ----------


def test_duration_and_words_per_min_of_normal_speech():
    stats = compute_fluency(timed_words(normal(10)))

    # the gap before the first word is not part of the answer
    expected_duration = 10 * NORMAL + 9 * SMALL_GAP
    assert stats.duration_s == pytest.approx(expected_duration)
    assert stats.words_per_min == pytest.approx(10 / (expected_duration / 60))


def test_zero_duration_gives_zero_stats():
    words = [Word(start=1.0, end=1.0, word=" kot", probability=1.0)]

    assert compute_fluency(words) == zero_stats()


# ---------- fillers and words without letters ----------


def test_filler_is_a_hesitation_and_not_a_spoken_word():
    spec = normal(5) + [("yyy", SMALL_GAP, NORMAL)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert hesitation_count(stats) == 1
    assert stats.long_pauses == 0
    assert stats.words_per_min == pytest.approx(10 / (stats.duration_s / 60))


def test_word_without_letters_is_not_a_hesitation():
    spec = normal(5) + [("2026", SMALL_GAP, NORMAL)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert hesitation_count(stats) == 0


# ---------- one event per word ----------


def test_gap_and_stretch_on_same_word_count_once():
    spec = normal(5) + [("kot", 0.5, NORMAL * 7)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert hesitation_count(stats) == 1
    assert stats.long_pauses == 0


# ---------- thresholds ----------


@pytest.mark.parametrize(
    "gap, expected_hesitations, expected_long_pauses",
    [
        (0.3999, 0, 0),
        (0.4, 1, 0),
        (0.4001, 1, 0),
        (1.9999, 1, 0),
        (2.0, 1, 0),
        (2.0001, 1, 1),
    ],
)
def test_gap_thresholds_are_inclusive_and_exclusive_as_documented(
    gap, expected_hesitations, expected_long_pauses
):
    # the first word ends at exactly 0.0, so the gap is exactly `gap`
    words = [
        Word(start=-NORMAL, end=0.0, word=" kot", probability=1.0),
        Word(start=gap, end=gap + NORMAL, word=" kot", probability=1.0),
    ]
    # explicit thresholds: the test checks >= and >, not the tuned defaults
    params = FluencyParams(min_gap_s=0.4, long_pause_s=2.0)

    stats = compute_fluency(words, params)

    assert hesitation_count(stats) == expected_hesitations
    assert stats.long_pauses == expected_long_pauses


@pytest.mark.parametrize(
    "stretch, expected_hesitations",
    [
        (5.5, 0),
        (6.0, 1),  # min_stretch is inclusive
        (6.5, 1),
    ],
)
def test_stretch_threshold_is_inclusive(stretch, expected_hesitations):
    # NORMAL x 5.5 / 6 / 6.5 are binary-exact, so the stretch is exact too;
    # explicit threshold: the test checks >=, not the tuned default
    spec = normal(5) + [("kot", SMALL_GAP, NORMAL * stretch)] + normal(5)

    stats = compute_fluency(timed_words(spec), FluencyParams(min_stretch=6.0))

    assert hesitation_count(stats) == expected_hesitations


def test_custom_params_change_the_result():
    words = timed_words(normal(5) + [("kot", 0.5, NORMAL)] + normal(5))

    default_stats = compute_fluency(words)
    custom_stats = compute_fluency(words, FluencyParams(min_gap_s=0.6))

    assert hesitation_count(default_stats) == 1
    assert hesitation_count(custom_stats) == 0


# ---------- hesitation time ----------


def test_hesitation_time_of_a_gap():
    spec = normal(5) + [("kot", 0.5, NORMAL)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert stats.hesitation_time_ratio == pytest.approx(0.5 / stats.duration_s)


def test_hesitation_time_of_a_stretched_word_is_its_excess():
    spec = normal(5) + [("kot", SMALL_GAP, NORMAL * 7)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    excess = NORMAL * 7 - NORMAL  # word time - expected time
    assert stats.hesitation_time_ratio == pytest.approx(excess / stats.duration_s)


def test_hesitation_time_of_a_filler_is_its_whole_duration():
    spec = normal(5) + [("yyy", SMALL_GAP, NORMAL)] + normal(5)

    stats = compute_fluency(timed_words(spec))

    assert stats.hesitation_time_ratio == pytest.approx(NORMAL / stats.duration_s)


# ---------- helpers ----------


@pytest.mark.parametrize(
    "text, expected",
    [
        (" yyy", True),
        ("Eee.", True),
        ("yyyy", True),
        (" mmm,", True),
        (" że,", False),
        (" kot", False),
        ("y", False),
    ],
)
def test_is_filler(text, expected):
    assert is_filler(text, FluencyParams()) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (" Jeśli,", "jeśli"),
        (" 2026", ""),
        (" ŻÓŁĆ!", "żółć"),
        ("Eee.", "eee"),
        ("Ala ma kota.", "alamakota"),
        ("", ""),
        ("123!?", ""),
    ],
)
def test_clean(text, expected):
    assert clean(text) == expected
