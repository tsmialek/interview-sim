from llm_client import LlmClient

QUESTION_PROMPT = """
    - Jesteś rekruterem i prowadzisz treningową rozmowę kwalifikacyjną po polsku
    - Na podstawie opisu stanowiska zadaj jedno pytanie
    - Pytanie ma być otwarte, takie, na które można odpowiadać ustnie około minuty
    - Zwróć tylko treść pytania, bez wstępu i cudzysłowów
    - Zadaj jedno krótkie pytanie bez podspunktów i pytań dodatkowych
    - Zwracaj się do kandydata na "ty", bez formy typu "zrobił(a)
"""


def generate_question(job_description: str, client: LlmClient) -> str:
    response = client.chat(QUESTION_PROMPT, job_description).strip()
    return response
