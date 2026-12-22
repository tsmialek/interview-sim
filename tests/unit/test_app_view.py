import re
from html import unescape

import pytest

from app_view import render_feedback, render_fluency, render_result, render_transcript
from feedback import RUBRIC, Feedback
from log_runs import Detection
from report import FluencyStats, build_report

TEXT = "pracowałem w dżirze i w Redis <b>dużo</b>"
JIRA = Detection(
    text="dżirze", position=13, base_term="Jira", source="dictionary+herbert"
)
REDIS = Detection(text="Redis", position=24, base_term=None, source="herbert")
FLUENCY = FluencyStats(
    duration_s=62.4,
    words_per_min=120.4,
    hesitations_per_min=4.25,
    hesitation_time_ratio=0.08,
    long_pauses=3,
)


def make_feedback() -> Feedback:
    return Feedback(
        scores=[
            {"criterion": name, "justification": f"powód {name}", "score": 4}
            for name in RUBRIC
        ],
        summary="Dobra <i>odpowiedź</i>",
    )


def speech_text(html: str) -> str:
    """Transcript as read by the user, without the names above the words."""
    speech = re.search(r'<p class="speech"[^>]*>(.*?)</p>', html, re.S).group(1)
    speech = re.sub(r"<rp>.*?</rp>|<rt>.*?</rt>", "", speech)
    return unescape(re.sub(r"<[^>]+>", "", speech))


def test_transcript_keeps_the_text_and_marks_each_term():
    html = render_transcript(build_report(TEXT, [REDIS, JIRA], FLUENCY))

    assert speech_text(html) == TEXT
    speech = html.split('<p class="legend">')[0]
    assert speech.count("<mark") == 2
    assert 'class="term sure" title="Jira, potwierdzony"' in speech
    assert 'class="term unsure" title="termin spoza słownika, niepotwierdzony"' in speech
    assert "<rt>Jira</rt>" in speech


def test_transcript_without_speech_explains_what_to_do():
    assert "nagraj odpowiedź jeszcze raz" in render_transcript(
        build_report(" ", [], FLUENCY)
    )


def test_result_without_speech_has_no_fluency():
    html = render_result("Pytanie?", build_report("", [], FLUENCY), None, "Cisza")

    assert 'class="fluency"' not in html
    assert "Cisza" in html


def test_fluency_shows_polish_numbers():
    html = render_fluency(FLUENCY)

    for value in ["<dd>120</dd>", "<dd>4,2</dd>", "<dd>3</dd>", "<dd>1:02</dd>", "8%"]:
        assert value in html


def test_feedback_shows_every_criterion_and_escapes_llm_text():
    html = render_feedback(make_feedback(), None)

    for name in RUBRIC:
        assert f"powód {name}" in html
    assert html.count('aria-label="Ocena 4 na 5"') == len(RUBRIC)
    assert "<i>odpowiedź" not in html


@pytest.mark.parametrize("error", ["Brak <połączenia>", None])
def test_llm_error_does_not_hide_transcript_and_fluency(error):
    html = render_result(
        "Pytanie?", build_report(TEXT, [JIRA], FLUENCY), None, error
    )

    assert speech_text(html) == TEXT
    assert "<dd>120</dd>" in html
    assert "Tym razem bez oceny" in html
    if error:
        assert "Brak &lt;połączenia&gt;" in html
