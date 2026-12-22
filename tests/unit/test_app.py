import wave
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError

from app import ask, assess, build_app, expected_seconds
from report import FluencyStats, build_report


class FakeLlm:
    def __init__(self, response="", error=None):
        self.response = response
        self.error = error

    def chat(self, system, user, schema=None):
        if self.error:
            raise self.error
        return self.response


def fake_answer(audio_path, question, pipeline):
    fluency = FluencyStats(
        duration_s=10,
        words_per_min=100,
        hesitations_per_min=1,
        hesitation_time_ratio=0.1,
        long_pauses=0,
    )
    return SimpleNamespace(
        question=question,
        report=build_report("mówię coś", [], fluency),
        feedback=None,
        feedback_error="LLM nie działa",
    )


def test_ask_returns_question():
    assert ask("Backend", FakeLlm("Co robisz?")) == ("Co robisz?", "")


@pytest.mark.parametrize(
    ("job", "llm", "message"),
    [
        ("  ", FakeLlm(), "opisz stanowisko"),
        ("Backend", None, "Bez klucza OpenAI"),
        (
            "Backend",
            FakeLlm(error=APIConnectionError(request=httpx.Request("POST", "http://x"))),
            "Nie udało się połączyć",
        ),
    ],
    ids=["no-job", "no-key", "no-network"],
)
def test_ask_explains_problems(job, llm, message):
    _, note = ask(job, llm)

    assert message in note


def test_assess_shows_progress_then_result_despite_llm_error():
    progress, result = list(assess("a.wav", " Pytanie? ", None, fake_answer))

    assert 'role="status"' in progress[1]
    assert "mówię coś" in result[1]
    assert "LLM nie działa" in result[1]


@pytest.mark.parametrize(
    ("audio", "question", "message"),
    [("a.wav", " ", "Brakuje pytania"), (None, "Pytanie?", "Brakuje odpowiedzi")],
)
def test_assess_needs_question_and_audio(audio, question, message):
    [(note, result)] = assess(audio, question, None, fake_answer)

    assert message in note
    assert result == ""


def test_assess_hides_traceback_of_broken_recording():
    def broken(*args):
        raise RuntimeError("secret detail")

    note, result = list(assess("a.wav", "Pytanie?", None, broken))[-1]

    assert "Nie udało się przetworzyć nagrania" in note
    assert "secret detail" not in note + result


def test_expected_seconds_grows_with_recording(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\0\0" * 16000 * 10)

    assert expected_seconds(str(path)) < expected_seconds("missing.wav")


def test_app_without_key_warns_on_the_page():
    demo = build_app(SimpleNamespace(llm=None), fake_answer)

    assert any(
        "Brakuje klucza OpenAI" in str(block.value or "")
        for block in demo.blocks.values()
        if hasattr(block, "value")
    )
