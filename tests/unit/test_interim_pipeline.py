import json

import httpx
import pytest
from openai import APIConnectionError

from feedback import RUBRIC
from interim_pipeline import BAD_RESPONSE, MISSING_KEY, NO_SPEECH, assess_with_retry
from fluency import zero_stats
from report import build_report

REPORT = build_report("mówię coś", [], zero_stats())
GOOD = json.dumps(
    {
        "scores": [
            {"criterion": name, "justification": "x", "score": 3} for name in RUBRIC
        ],
        "summary": "s",
    }
)


class FakeLlm:
    """Gives the prepared responses one by one; an exception is raised."""

    def __init__(self, *responses):
        self.responses = list(responses)

    def chat(self, system, user, schema=None):
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_bad_response_is_retried_once():
    feedback, error = assess_with_retry("P?", REPORT, FakeLlm("not json", GOOD))

    assert feedback is not None
    assert error is None


@pytest.mark.parametrize(
    ("report", "llm", "message"),
    [
        (REPORT, FakeLlm("bad", "bad"), BAD_RESPONSE),
        (REPORT, None, MISSING_KEY),
        (build_report("", [], zero_stats()), FakeLlm(), NO_SPEECH),
        (
            REPORT,
            FakeLlm(APIConnectionError(request=httpx.Request("POST", "http://x"))),
            "Nie udało się połączyć z OpenAI. Sprawdź internet i spróbuj ponownie.",
        ),
    ],
    ids=["bad-twice", "no-key", "no-speech", "no-network"],
)
def test_problem_gives_message_instead_of_exception(report, llm, message):
    assert assess_with_retry("P?", report, llm) == (None, message)
