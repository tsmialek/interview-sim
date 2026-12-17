import json

import pytest
from pydantic import ValidationError

from feedback import RUBRIC, SYSTEM_PROMPT, Feedback, assess_answer


class FakeClient:
    """Returns a fixed response and remembers what it was asked."""

    def __init__(self, response: str) -> None:
        self.response = response

    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        self.system = system
        self.user = user
        self.schema = schema
        return self.response


def make_response(criteria: list[str], score: int = 3) -> str:
    scores = [
        {"criterion": name, "justification": "uzasadnienie", "score": score}
        for name in criteria
    ]
    return json.dumps({"scores": scores, "summary": "podsumowanie"})


def assess(client: FakeClient) -> Feedback:
    return assess_answer("Co robisz?", "Odpowiedź: biegam", RUBRIC, client)


def test_valid_json_gives_feedback():
    feedback = assess(FakeClient(make_response(list(RUBRIC))))

    assert [item.criterion for item in feedback.scores] == list(RUBRIC)
    assert feedback.summary == "podsumowanie"


def test_client_gets_rules_question_rubric_report_and_schema():
    client = FakeClient(make_response(list(RUBRIC)))

    assess(client)

    assert client.system == SYSTEM_PROMPT
    assert "Co robisz?" in client.user
    assert "Odpowiedź: biegam" in client.user
    for name, description in RUBRIC.items():
        assert f"{name}: {description}" in client.user
    assert client.schema == Feedback.model_json_schema()


def test_order_of_criteria_does_not_matter():
    feedback = assess(FakeClient(make_response(list(reversed(RUBRIC)))))

    assert len(feedback.scores) == len(RUBRIC)


def test_invalid_json_raises_clear_error():
    with pytest.raises(ValidationError, match="Invalid JSON"):
        assess(FakeClient("Oto moja ocena:"))


@pytest.mark.parametrize("score", [0, 6])
def test_score_outside_scale_raises_error(score):
    with pytest.raises(ValidationError):
        assess(FakeClient(make_response(list(RUBRIC), score=score)))


@pytest.mark.parametrize(
    "criteria",
    [[], list(RUBRIC)[:-1], list(RUBRIC) + ["styl"]],
    ids=["empty", "missing", "repeated"],
)
def test_criteria_not_matching_rubric_raise_error(criteria):
    with pytest.raises(ValueError, match="nie pasują do rubryki"):
        assess(FakeClient(make_response(criteria)))
