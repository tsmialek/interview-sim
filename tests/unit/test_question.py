from question import QUESTION_PROMPT, generate_question


class FakeClient:
    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        self.system = system
        self.user = user
        self.schema = schema
        return "\n Jak dbasz o jakość kodu? \n"


def test_generate_question_returns_clean_question():
    client = FakeClient()

    question = generate_question("Backend developer, .NET", client)

    assert question == "Jak dbasz o jakość kodu?"
    assert client.system == QUESTION_PROMPT
    assert client.user == "Backend developer, .NET"
    assert client.schema is None
