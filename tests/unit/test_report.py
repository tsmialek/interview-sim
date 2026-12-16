import pytest
from pydantic import ValidationError

from log_runs import Detection
from report import FluencyStats, build_report

TEXT = "pracowałem w dżirze i w redisie"

FLUENCY = FluencyStats(
    duration_s=10.0,
    words_per_min=120.0,
    hesitations_per_min=6.0,
    hesitation_time_ratio=0.1,
    long_pauses=0,
)


def detection(text: str, base_term: str | None = "Jira", source="dictionary"):
    return Detection(
        text=text, position=TEXT.index(text), base_term=base_term, source=source
    )


def test_build_report_keeps_text_and_sorts_terms_by_position():
    redis = detection("redisie", base_term=None, source="herbert")
    jira = detection("dżirze", source="dictionary+herbert")

    report = build_report(TEXT, [redis, jira], FLUENCY)

    assert report.text == TEXT
    assert report.terms == [jira, redis]
    assert report.fluency == FLUENCY


def test_build_report_accepts_no_detections():
    report = build_report(TEXT, [], FLUENCY)

    assert report.terms == []


def test_build_report_rejects_detection_not_at_its_position():
    # text after variant 3 replacements: "dżirze" -> "Jira" shifts the positions
    replaced_text = "pracowałem w Jira i w redisie"

    with pytest.raises(ValueError, match="not found at position"):
        build_report(replaced_text, [detection("redisie")], FLUENCY)


def test_build_report_rejects_detection_past_end_of_text():
    beyond = Detection(text="Jira", position=100, base_term="Jira", source="llm")

    with pytest.raises(ValueError, match="not found at position"):
        build_report(TEXT, [beyond], FLUENCY)


def test_build_report_rejects_overlapping_detections():
    whole = detection("dżirze")
    part = Detection(
        text="irze", position=TEXT.index("irze"), base_term="Jira", source="llm"
    )

    with pytest.raises(ValueError, match="overlaps"):
        build_report(TEXT, [whole, part], FLUENCY)


def test_detection_rejects_unknown_source():
    with pytest.raises(ValidationError):
        Detection(text="dżirze", position=13, base_term="Jira", source="slm")
