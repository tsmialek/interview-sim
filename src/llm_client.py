from typing import Protocol


class LlmClient(Protocol):
    def chat(self, system: str, user: str, schema: dict | None = None) -> str: ...
