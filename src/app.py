"""Gradio application: job description, question, recorded answer, assessment.

Run from the project root: ``python src/app.py``.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import av
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAIError

from app_view import render_note, render_progress, render_result
from constants import PROJECT_DIR

# After the end-to-end task is merged: from pipeline import ...
from interim_pipeline import answer_question, load_pipeline
from openai_client import explain_openai_error
from question import generate_question

CSS_PATH = Path(__file__).with_name("app.css")
MISSING_KEY = (
    "Brakuje klucza OpenAI. Ustaw zmienną OPENAI_API_KEY i uruchom aplikację ponownie "
    "(instrukcja w README). Bez klucza możesz wpisać własne pytanie i dostać "
    "transkrypcję z płynnością, ale bez oceny."
)
NO_QUESTION_WITHOUT_KEY = (
    "Bez klucza OpenAI nie ułożę pytania. Wpisz własne w polu „Pytanie”."
)
EXAMPLE_JOBS = {
    "Backend .NET": "Backend developer. C#, .NET, PostgreSQL, Docker, praca z kolejkami i zadaniami w tle.",
    "Frontend React": "Frontend developer. React, TypeScript, Next.js, dbałość o dostępność i wydajność.",
    "DevOps": "Inżynier DevOps. Kubernetes, CI/CD, Terraform, monitoring w Grafanie, chmura AWS.",
}
HEADER = """
<header class="masthead">
  <h1>Symulator rozmowy</h1>
  <p>Dostajesz pytanie, odpowiadasz na głos, a potem widzisz swoją wypowiedź z uwagami.</p>
</header>"""

logger = logging.getLogger(__name__)


def expected_seconds(audio_path: str) -> float:
    """Estimate the processing time from the length of the recording."""
    try:
        with av.open(audio_path) as container:
            length = (container.duration or 0) / av.time_base
    except (av.FFmpegError, OSError):
        length = 0
    # browser recordings may carry no duration; 60 s is the usual answer
    return 8 + 0.35 * (length or 60)


def ask(job: str, llm: Any) -> tuple[Any, str]:
    """Return (question update, note) for the job description."""
    if not job.strip():
        return gr.skip(), render_note("Najpierw opisz stanowisko, choćby jednym zdaniem.")
    if llm is None:
        return gr.skip(), render_note(NO_QUESTION_WITHOUT_KEY)
    try:
        return generate_question(job.strip(), llm), ""
    except OpenAIError as error:
        logger.warning("Question generation failed", exc_info=True)
        return gr.skip(), render_note(explain_openai_error(error))


def assess(
    audio_path: str | None,
    question: str,
    pipeline: Any,
    answer: Callable[..., Any] = answer_question,
) -> Iterator[tuple[str, str]]:
    """Yield (note, result): first the waiting panel, then the result sheet."""
    if not question.strip():
        yield render_note("Brakuje pytania. Kliknij „Zadaj mi pytanie” albo wpisz własne."), ""
        return
    if not audio_path:
        yield render_note("Brakuje odpowiedzi. Nagraj ją albo wgraj plik."), ""
        return

    yield "", render_progress(expected_seconds(audio_path))
    try:
        result = answer(audio_path, question.strip(), pipeline)
    except Exception:  # last line of defence: the user gets a message, the log a traceback
        logger.exception("Processing %s failed", audio_path)
        yield (
            render_note(
                "Nie udało się przetworzyć nagrania. Sprawdź, czy plik da się odtworzyć, "
                "i spróbuj ponownie. Szczegóły są w terminalu."
            ),
            "",
        )
        return
    yield (
        "",
        render_result(
            result.question, result.report, result.feedback, result.feedback_error
        ),
    )


def build_app(pipeline: Any, answer: Callable[..., Any] = answer_question) -> gr.Blocks:
    """Build the interface around already loaded models."""

    def on_ask(job: str) -> tuple[Any, str]:
        return ask(job, pipeline.llm)

    def on_assess(audio_path: str | None, question: str) -> Iterator[tuple[str, str]]:
        yield from assess(audio_path, question, pipeline, answer)

    with gr.Blocks(
        title="Symulator rozmowy",
        analytics_enabled=False,
        delete_cache=(3600, 3600),  # recordings are personal data, keep them for an hour
    ) as demo:
        gr.HTML(HEADER, padding=False)
        if pipeline.llm is None:
            gr.HTML(render_note(MISSING_KEY, "notice"), padding=False)

        with gr.Row(elem_id="desk", equal_height=True):
            with gr.Column(scale=4, min_width=300, elem_id="job"):
                job = gr.Textbox(
                    label="Na jakie stanowisko?",
                    placeholder="Wklej ogłoszenie albo opisz rolę własnymi słowami",
                    lines=4,
                    max_lines=12,
                    elem_id="job-text",
                )
                with gr.Row(elem_id="examples"):
                    for name, text in EXAMPLE_JOBS.items():
                        gr.Button(name, size="sm", min_width=60).click(
                            lambda text=text: text,
                            outputs=job,
                            queue=False,
                            api_visibility="private",
                        )
                ask_button = gr.Button("Zadaj mi pytanie", elem_id="ask")
                ask_note = gr.HTML(padding=False, elem_classes="slot")

            with gr.Column(scale=7, min_width=320, elem_id="answer"):
                question = gr.Textbox(
                    label="Pytanie",
                    placeholder="Tu pojawi się pytanie. Możesz też wpisać własne.",
                    lines=2,
                    max_lines=6,
                    elem_id="question",
                )
                audio = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Twoja odpowiedź",
                    editable=False,
                    buttons=[],  # no download or share: recordings are personal data
                    elem_id="audio",
                    waveform_options=gr.WaveformOptions(
                        waveform_color="#9aa5b8", waveform_progress_color="#1f3fd1"
                    ),
                )
                assess_button = gr.Button(
                    "Oceń odpowiedź", variant="primary", elem_id="assess"
                )
                assess_note = gr.HTML(padding=False, elem_classes="slot")

        result = gr.HTML(padding=False, elem_id="result")

        ask_button.click(
            lambda: gr.Button("Układam pytanie…", interactive=False),
            outputs=ask_button,
            queue=False,
            api_visibility="private",
        ).then(
            on_ask,
            inputs=job,
            outputs=[question, ask_note],
            show_progress="hidden",
            concurrency_limit=8,  # only waits for the API
            api_visibility="private",
        ).then(
            lambda question: gr.Button(
                "Zadaj inne pytanie" if question else "Zadaj mi pytanie",
                interactive=True,
            ),
            inputs=question,
            outputs=ask_button,
            queue=False,
            api_visibility="private",
        )
        assess_button.click(
            lambda: gr.Button("Oceniam…", interactive=False),
            outputs=assess_button,
            queue=False,
            api_visibility="private",
        ).then(
            on_assess,
            inputs=[audio, question],
            outputs=[assess_note, result],
            show_progress="hidden",
            scroll_to_output=True,
            concurrency_limit=1,  # one Whisper model, answers wait in a queue
            api_visibility="private",
        ).then(
            lambda: gr.Button("Oceń odpowiedź", interactive=True),
            outputs=assess_button,
            queue=False,
            api_visibility="private",
        )
    return demo


def launch_options() -> dict[str, Any]:
    """Look and server settings, passed to ``demo.launch``."""
    return {
        "theme": gr.themes.Base(
            font=[gr.themes.GoogleFont("Schibsted Grotesk"), "system-ui", "sans-serif"],
        ),
        "css_paths": CSS_PATH,
        "head": (
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
            'family=Literata:opsz,wght@7..72,400;7..72,500&display=swap">'
            # Gradio drops @property from css files; it drives the seconds counter
            '<style>@property --s{syntax:"<integer>";inherits:false;initial-value:0}</style>'
        ),
        "footer_links": [],
        "ssr_mode": False,
        "max_file_size": "50mb",
    }


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    load_dotenv(PROJECT_DIR / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        print(f"\n{MISSING_KEY}\n")

    print("Ładuję modele, to może potrwać do minuty…")
    try:
        pipeline = load_pipeline()
    except FileNotFoundError as error:
        sys.exit(f"\n{error}")

    build_app(pipeline).launch(inbrowser=True, **launch_options())


if __name__ == "__main__":
    main()
