from openai import OpenAI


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
            text={"format": text_format},
        )
        return response.output_text
