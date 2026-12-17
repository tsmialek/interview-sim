from typing import get_args

import pytest

from log_runs import Detection, DetectionSource
from render_report import (
    SOURCE_LABELS,
    annotate_text,
    format_annotation,
    render_report,
)
from report import FluencyStats, build_report

TEXT = "pracowałem w dżirze i w redisie na produkcji"

JIRA = Detection(text="dżirze", position=13, base_term="Jira", source="dictionary")
REDIS = Detection(text="redisie", position=24, base_term=None, source="herbert")

FLUENCY = FluencyStats(
    duration_s=10.0,
    words_per_min=120.0,
    hesitations_per_min=6.0,
    hesitation_time_ratio=0.04,
    long_pauses=3,
)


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


def test_render_report_contains_annotated_text_and_fluency():
    report = build_report(TEXT, [JIRA], FLUENCY)

    result = render_report(report)

    assert annotate_text(report) in result
    for value in ["10.0", "120.0", "6.0", "0.04", "): 3"]:
        assert value in result
