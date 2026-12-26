from typing import get_args

import pytest

from fluency import FluencyParams
from log_runs import Detection, DetectionSource
from render_report import (
    DEV_SAMPLE_NOTE,
    SOURCE_LABELS,
    ReferenceRange,
    annotate_text,
    compare_to_dev,
    format_annotation,
    format_reference,
    matches_dev_params,
    render_fluency,
    render_report,
)
from report import AnswerReport, FluencyStats, build_report

TEXT = "pracowałem w dżirze i w redisie na produkcji"

JIRA = Detection(text="dżirze", position=13, base_term="Jira", source="dictionary")
REDIS = Detection(text="redisie", position=24, base_term=None, source="herbert")

# rate 120 is below the dev median; hesitations and time ratio are below the
# dev minimum
FLUENCY = FluencyStats(
    duration_s=10.0,
    words_per_min=120.0,
    hesitations_per_min=6.0,
    hesitation_time_ratio=0.04,
    long_pauses=3,
)


def report_with(fluency: FluencyStats = FLUENCY, text: str = TEXT) -> AnswerReport:
    """Build a report; the Jira detection only fits the default text."""
    detections = [JIRA] if text == TEXT else []
    return build_report(text, detections, fluency)



def test_every_source_has_a_label():
    assert set(SOURCE_LABELS) == set(get_args(DetectionSource))


def test_unknown_source_raises_error():
    unknown = Detection.model_construct(
        text="dżirze", position=13, base_term="Jira", source="unknown"
    )

    with pytest.raises(KeyError):
        format_annotation(unknown)


def test_annotation_stands_right_after_each_detection():
    result = annotate_text(build_report(TEXT, [JIRA, REDIS], FLUENCY))

    assert result == (
        "pracowałem w dżirze [termin: Jira, niepotwierdzony]"
        " i w redisie [termin?, niepotwierdzony] na produkcji"
    )


def test_removing_annotations_gives_original_text():
    result = annotate_text(build_report(TEXT, [JIRA, REDIS], FLUENCY))

    for detection in [JIRA, REDIS]:
        result = result.replace(" " + format_annotation(detection), "")

    assert result == TEXT


def test_no_detections_leaves_text_unchanged():
    assert annotate_text(build_report(TEXT, [], FLUENCY)) == TEXT




def test_report_has_no_indentation_or_leading_blank_line():
    result = render_report(report_with())

    assert result.startswith("Odpowiedź kandydata:")
    assert not any(line.startswith(" ") for line in result.splitlines())


def test_report_contains_annotated_text():
    report = report_with()

    assert annotate_text(report) in render_report(report)


def test_braces_in_answer_text_are_kept():
    text = "użyłem {placeholder} w szablonie"

    assert text in render_report(report_with(text=text))



def test_hesitations_are_labelled_as_rate():
    result = render_report(report_with())

    assert "wahania na minutę: 6.0" in result
    assert "liczba wahań" not in result


def test_hesitation_time_ratio_is_a_percentage():
    assert "wahania zajmują 4% czasu" in render_report(report_with())


def test_long_pause_label_uses_long_pause_s():
    report = report_with()

    assert "długie pauzy (ponad 2 s): 3" in render_report(report)
    assert "długie pauzy (ponad 2.5 s): 3" in render_report(
        report, FluencyParams(long_pause_s=2.5)
    )


def test_report_contains_duration():
    assert "czas wypowiedzi: 10 s" in render_report(report_with())



def test_report_shows_dev_ranges_and_small_sample_note():
    result = render_report(report_with())

    assert DEV_SAMPLE_NOTE in result
    assert "dev: 106–153, mediana 123" in result
    assert "dev: 6.9–15.8, mediana 11.3" in result
    assert "dev: 10%–27%, mediana 14%" in result


def test_report_compares_values_with_dev():
    result = render_report(report_with())

    assert (
        "120 słów na minutę (dev: 106–153, mediana 123; poniżej mediany dev)"
        in result
    )
    assert (
        "6.0 (dev: 6.9–15.8, mediana 11.3; mniej niż we wszystkich nagraniach dev)"
        in result
    )
    assert (
        "4% czasu (dev: 10%–27%, mediana 14%; mniej niż we wszystkich nagraniach dev)"
        in result
    )


def test_other_thresholds_hide_dev_comparison():
    fluency_part = render_fluency(FLUENCY, FluencyParams(min_stretch=6.0))

    assert "bez porównania z dev" in fluency_part
    assert "(dev:" not in fluency_part
    assert "mediana" not in fluency_part
    assert DEV_SAMPLE_NOTE not in fluency_part

    assert "tempo: 120 słów na minutę" in fluency_part
    assert "wahania na minutę: 6.0" in fluency_part
    assert "wahania zajmują 4% czasu" in fluency_part
    assert "długie pauzy (ponad 2 s): 3" in fluency_part


def test_default_params_match_dev_reference_params():

    assert matches_dev_params(FluencyParams())


# ---------- helpers ----------

REF = ReferenceRange(low=10, median=20, high=30)


@pytest.mark.parametrize(
    "value, expected",
    [
        (31, "więcej niż we wszystkich nagraniach dev"),
        (30, "powyżej mediany dev"),
        (25, "powyżej mediany dev"),
        (20, "na poziomie mediany dev"),
        (15, "poniżej mediany dev"),
        (10, "poniżej mediany dev"),
        (9, "mniej niż we wszystkich nagraniach dev"),
    ],
)
def test_compare_to_dev(value, expected):
    assert compare_to_dev(value, REF) == expected


@pytest.mark.parametrize(
    "ref, fmt, expected",
    [
        (ReferenceRange(0.10, 0.14, 0.27), ".0%", "dev: 10%–27%, mediana 14%"),
        (ReferenceRange(6.9, 11.3, 15.8), ".1f", "dev: 6.9–15.8, mediana 11.3"),
        (ReferenceRange(106, 123, 153), ".0f", "dev: 106–153, mediana 123"),
    ],
)
def test_format_reference(ref, fmt, expected):
    assert format_reference(ref, fmt) == expected
