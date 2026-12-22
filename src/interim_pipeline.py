"""Stand-in for ``pipeline.py`` until the end-to-end task is merged.

It keeps the agreed contract (``load_pipeline``, ``answer_question``,
``AnswerResult``) and does the real work with functions that already exist:
Whisper with the variant 2 settings, the variant 5a term detection, fluency
statistics and the LLM feedback. ``app.py`` uses nothing else from here, so
after the merge this file is deleted and one import in ``app.py`` changes.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import pandas as pd
from faster_whisper import WhisperModel
from openai import OpenAIError
from pydantic import BaseModel

from constants import MODEL_DIR
from feedback import RUBRIC, Feedback, assess_answer
from fluency import compute_fluency
from herbert_detector import Ner, find_herbert_detections, gate_detections, load_herbert
from llm_client import LlmClient
from log_runs import DictionaryConfig, HerbertConfig, WhisperConfig
from openai_client import OpenAiClient, explain_openai_error
from process import find_dictionary_detections, transcribe
from project_data import ProjectRepository
from render_report import render_report
from report import AnswerReport, build_report

LLM_MODEL = "gpt-6-luna"
MISSING_KEY = "Brakuje klucza OpenAI, więc odpowiedź nie została oceniona."
NO_SPEECH = "Nie ma czego ocenić, bo w nagraniu nie słychać wypowiedzi."
BAD_RESPONSE = "Model dwa razy zwrócił ocenę w złym formacie. Spróbuj ocenić odpowiedź ponownie."

logger = logging.getLogger(__name__)


class AnswerResult(BaseModel):
    """Result of one answer; ``feedback`` is None when ``feedback_error`` is set."""

    question: str
    report: AnswerReport
    feedback: Feedback | None
    feedback_error: str | None


@dataclass
class Pipeline:
    """Models loaded once at startup; ``llm`` is None without an API key."""

    whisper_model: WhisperModel
    whisper_config: WhisperConfig
    dictionary: pd.DataFrame
    dictionary_config: DictionaryConfig
    ner: Ner
    herbert_config: HerbertConfig
    llm: LlmClient | None


def load_pipeline() -> Pipeline:
    """Load every model. Raises FileNotFoundError when HerBERT was not pulled."""
    if not (MODEL_DIR / "herbert-terms" / "model.safetensors").is_file():
        raise FileNotFoundError(
            "Brakuje modelu HerBERT. Pobierz go: dvc pull models/herbert-terms.dvc"
        )

    project = ProjectRepository()
    whisper_config = WhisperConfig(
        model="large-v3-turbo",
        device="cpu",
        compute_type="int8",
        language="pl",
        beam_size=5,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        vad_filter=True,
        hotwords=project.get_hotwords(),
    )
    herbert_config = HerbertConfig(
        model_path="models/herbert-terms",
        model_md5="",
        aggregation_strategy="first",
        min_score=0.5,
    )
    return Pipeline(
        whisper_model=WhisperModel(
            whisper_config.model,
            device=whisper_config.device,
            compute_type=whisper_config.compute_type,
        ),
        whisper_config=whisper_config,
        # terms are hidden only to measure recall, the application uses all of them
        dictionary=project.get_dictionary(exclude_hidden=False),
        dictionary_config=DictionaryConfig(
            terms_sha="", hidden_terms_sha="", rapidfuzz_threshold=80.0
        ),
        ner=load_herbert(herbert_config),
        herbert_config=herbert_config,
        llm=OpenAiClient(LLM_MODEL) if os.environ.get("OPENAI_API_KEY") else None,
    )


def answer_question(audio_path: str, question: str, pipeline: Pipeline) -> AnswerResult:
    """Transcribe, analyse and score one recorded answer.

    An LLM problem never raises: the report is returned with ``feedback_error``.
    """
    artifact = transcribe(pipeline.whisper_model, pipeline.whisper_config, audio_path)
    text = artifact.final_text
    detections = gate_detections(
        find_dictionary_detections(
            text, pipeline.dictionary, pipeline.dictionary_config
        ),
        find_herbert_detections(text, pipeline.ner, pipeline.herbert_config.min_score),
    )
    report = build_report(text, detections, compute_fluency(artifact.words))
    feedback, error = assess_with_retry(question, report, pipeline.llm)
    return AnswerResult(
        question=question, report=report, feedback=feedback, feedback_error=error
    )


def assess_with_retry(
    question: str, report: AnswerReport, llm: LlmClient | None
) -> tuple[Feedback | None, str | None]:
    """Return (feedback, None) or (None, message); one retry on a bad response."""
    if not report.text.strip():
        return None, NO_SPEECH
    if llm is None:
        return None, MISSING_KEY

    rendered = render_report(report)
    for _ in range(2):
        try:
            return assess_answer(question, rendered, RUBRIC, llm), None
        except ValueError:  # includes pydantic.ValidationError
            logger.warning("LLM returned invalid feedback", exc_info=True)
        except OpenAIError as error:
            logger.warning("LLM call failed", exc_info=True)
            return None, explain_openai_error(error)
    return None, BAD_RESPONSE
