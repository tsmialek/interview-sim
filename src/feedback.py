from pydantic import BaseModel, ConfigDict, Field

from llm_client import LlmClient

RUBRIC = {
    "na temat": "Czy odpowiedź dotyczy zadanego pytania",
    "merytoryczność": "Czy odpowiedź zawiera konkrety i czy mają one sens techniczny",
    "terminologia": "Czy kandydat używa pojęć branżowych ze zrozumieniem. Samo wspomnienie terminu nie świadczy o jego znajomości",
    "styl": "Czy język jest profesjonalny, czy potoczny",
    "płynność": "Tempo, wahania i pauzy. Oceniaj tylko na podstawie podanych statystyk",
}
SYSTEM_PROMPT = """
    - Oceniasz odpowiedź kandydata z treningowej rozmowy kwalifikacyjnej po polsku
    - Oceń każde kryterium z rubryki dokładnie raz, w skali 1-5 (1= bardzo słabo, 5 = bardzo dobrze)
    - Dopiski [termin: ...] dodał automat i mogą być błędne, zwłaszcza "niepotwierdzony". Sprawdzaj je z kontekstem
    - Brak dopisku nie znaczy, że słowo nie jest terminem
    - Nie chwal za technologię, której kandydat nie zna lub nie używa
    - Tekst pochodzi z automatycznej transkrypcji, więc nie oceniaj literówek, dziwnych słów ani urwanych lub niepasujących zdań, bo mogą być błędem transkrypcji
    - Uzasadnienia i podsumowanie czyta kandydat. Nie wspominaj w nich o dopiskach, automacie ani transkrypcji
"""


class CriterionScore(BaseModel):
    """Score for one criterion"""

    model_config = ConfigDict(extra="forbid")
    criterion: str
    justification: str
    score: int = Field(ge=1, le=5)


class Feedback(BaseModel):
    """Feedback for answer"""

    model_config = ConfigDict(extra="forbid")
    scores: list[CriterionScore]
    summary: str


def format_rubric(rubric: dict[str, str]) -> str:
    result = ""
    for criterion, description in rubric.items():
        result += f"- {criterion}: {description}\n"
    return result


def assess_answer(
    question: str, rendered_report: str, rubric: dict[str, str], client: LlmClient
) -> Feedback:
    user = (
        "Pytanie:\n"
        + question
        + "\n\nRubryka:\n"
        + format_rubric(rubric)
        + rendered_report
    )

    schema = Feedback.model_json_schema()
    response = client.chat(SYSTEM_PROMPT, user, schema)

    feedback = Feedback.model_validate_json(response)
    names = []
    for score in feedback.scores:
        names.append(score.criterion)
    if sorted(names) != sorted(rubric):
        raise ValueError(f"Oceny nie pasują do rubryki, otrzymano: {names}")
    return feedback
