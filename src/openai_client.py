from openai import (
    APIConnectionError,
    AuthenticationError,
    NotFoundError,
    OpenAI,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)


class OpenAiClient:
    def __init__(self, model: str):
        self.model = model
        self.api = OpenAI()

    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        text_format = {"type": "text"}
        if schema is not None:
            text_format = {
                "type": "json_schema",
                "name": "feedback",
                "schema": schema,
                "strict": True,
            }

        response = self.api.responses.create(
            model=self.model,
            instructions=system,
            input=user,
            text={"format": text_format},  # type: ignore
        )
        return response.output_text


def explain_openai_error(error: OpenAIError) -> str:
    """Return a message for the user: what happened and what to do about it."""
    if isinstance(error, AuthenticationError):
        return "OpenAI odrzuciło klucz API. Sprawdź wartość OPENAI_API_KEY."
    if isinstance(error, (PermissionDeniedError, NotFoundError)):
        return "Ten klucz API nie ma dostępu do wybranego modelu OpenAI."
    if isinstance(error, RateLimitError):
        return "Limit lub środki na koncie OpenAI się skończyły. Sprawdź konto albo spróbuj za chwilę."
    if isinstance(error, APIConnectionError):  # includes APITimeoutError
        return "Nie udało się połączyć z OpenAI. Sprawdź internet i spróbuj ponownie."
    return "OpenAI zwróciło błąd. Spróbuj ponownie za chwilę."
