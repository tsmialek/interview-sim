"""End-to-end path for one answer: audio file + question -> AnswerResult.

Two moments:
- app start (once): ``load_pipeline`` loads Whisper, HerBERT and the LLM
  client and builds the detector and corrector chosen in the config,
- every answer: ``answer_question`` only uses what was loaded.

The app (notebook, Gradio, API) owns the ``Pipeline`` and decides how long it
lives. ``answer_question`` has no branches on the variant: the choice is made
once, in ``load_pipeline``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, model_validator

from constants import PROJECT_DIR
from detectors import (
    DictionaryDetector,
    GatedHerbertDetector,
    HerbertDetector,
    TermDetector,
)
from feedback import RUBRIC, Feedback, assess_answer
from fluency import compute_fluency
from herbert_detector import Ner, load_herbert
from llm_client import LlmClient
from log_runs import (
    Detection,
    HerbertConfig,
    Replacement,
    TranscribeArtifact,
    WhisperConfig,
)
from project_data import ProjectRepository, require_synced_model
from render_report import render_report
from report import AnswerReport, build_report

PIPELINE_CONFIG_PATH = PROJECT_DIR / "config" / "pipeline.json"
HERBERT_MODEL = "herbert-terms"

Transcriber = Callable[[str | Path], TranscribeArtifact]


class PipelineConfig(BaseModel):
    """What the end-to-end path uses; stored in every AnswerResult.

    - whisper: transcription settings (variant 2)
    - detector: which TermDetector ``load_pipeline`` builds
    - rapidfuzz_threshold: dictionary fuzzy threshold, 0-100 (``fuzz.ratio``)
    - herbert: required for "dictionary+herbert"; ``model_md5`` pins the model,
      so a retrained model needs a config change instead of silently changing
      results
    - corrector: which Corrector ``load_pipeline`` builds
    - llm_model: model name passed to the LLM client
    """

    model_config = ConfigDict(extra="forbid")

    whisper: WhisperConfig
    detector: Literal["dictionary", "dictionary+herbert"]
    rapidfuzz_threshold: float
    herbert: HerbertConfig | None = None
    corrector: Literal["none"] = "none"
    llm_model: str

    @model_validator(mode="after")
    def _herbert_when_needed(self) -> "PipelineConfig":
        if self.detector == "dictionary+herbert" and self.herbert is None:
            raise ValueError('detector "dictionary+herbert" needs herbert settings')
        return self


class Correction(BaseModel):
    """Output of a correction step: corrected text and what was replaced.

    Detections and the report stay on the input text; ``text`` is for display.
    """

    text: str
    replacements: list[Replacement]


class Corrector(Protocol):
    """Proposes a corrected text from the input text and its detections."""

    name: str

    def correct(self, text: str, detections: list[Detection]) -> Correction: ...


class NoCorrection:
    """Keeps the text as it is."""

    name = "none"

    def correct(self, text: str, detections: list[Detection]) -> Correction:
        return Correction(text=text, replacements=[])


class AnswerResult(BaseModel):
    """Everything about one answer; what to show is up to the UI.

    - report: text of the transcription, its terms and fluency (what the LLM got)
    - correction: corrected text for display (same as report.text without a corrector)
    - feedback: None when the LLM did not return valid scores; then
      feedback_error says why
    - config: settings that produced this result
    """

    question: str
    report: AnswerReport
    correction: Correction
    feedback: Feedback | None
    feedback_error: str | None
    config: PipelineConfig


@dataclass
class Pipeline:
    """Loaded parts of the path, built once by ``load_pipeline``."""

    config: PipelineConfig
    transcribe: Transcriber
    detector: TermDetector
    corrector: Corrector
    llm: LlmClient


def read_pipeline_config(path: Path = PIPELINE_CONFIG_PATH) -> PipelineConfig:
    """Read and validate the pipeline config file."""
    return PipelineConfig.model_validate_json(path.read_text(encoding="utf-8"))


def load_whisper(config: WhisperConfig) -> Transcriber:
    """Load Whisper once and return a function that transcribes one file."""
    from process import load_whisper_model, transcribe

    return partial(transcribe, load_whisper_model(config), config)


def make_openai_client(model: str) -> LlmClient:
    """OpenAI client; imported here so tests run without the openai package."""
    from openai_client import OpenAiClient

    return OpenAiClient(model=model)


def load_pipeline(
    config: PipelineConfig,
    project_repo: ProjectRepository,
    load_transcriber: Callable[[WhisperConfig], Transcriber] = load_whisper,
    load_ner: Callable[[HerbertConfig], Ner] = load_herbert,
    make_llm: Callable[[str], LlmClient] = make_openai_client,
) -> Pipeline:
    """Load the models and build the pipeline described by ``config``.

    Uses the full dictionary (hidden terms included): hiding terms is only for
    measuring recall on unseen terms. For "dictionary+herbert" checks the
    model like variant 5a and raises ValueError when its DVC hash differs from
    ``config.herbert.model_md5``.
    """
    detector: TermDetector = DictionaryDetector(
        project_repo.get_dictionary(exclude_hidden=False), config.rapidfuzz_threshold
    )
    if config.detector == "dictionary+herbert":
        assert config.herbert is not None
        model_md5 = require_synced_model(project_repo, HERBERT_MODEL)
        if model_md5 != config.herbert.model_md5:
            raise ValueError(
                f"config expects HerBERT model {config.herbert.model_md5}, "
                f"models/{HERBERT_MODEL}.dvc has {model_md5}: "
                "update herbert.model_md5 in the config after checking the new model"
            )
        herbert = HerbertDetector(load_ner(config.herbert), config.herbert.min_score)
        detector = GatedHerbertDetector(detector, herbert)

    return Pipeline(
        config=config,
        transcribe=load_transcriber(config.whisper),
        detector=detector,
        corrector=NoCorrection(),
        llm=make_llm(config.llm_model),
    )


def assess_with_retry(
    question: str,
    rendered_report: str,
    llm: LlmClient,
    rubric: dict[str, str] = RUBRIC,
    attempts: int = 2,
) -> tuple[Feedback | None, str | None]:
    """Ask the LLM for feedback, retrying when the answer has a wrong shape.

    Retries on ValueError only: invalid JSON or scores outside the scale
    (pydantic ValidationError is a ValueError) and criteria that do not match
    the rubric. Network errors and rate limits are retried by the OpenAI SDK
    and other errors are raised. Returns (feedback, None) or, after the last
    failed attempt, (None, error message).
    """
    error = ""
    for _ in range(attempts):
        try:
            return assess_answer(question, rendered_report, rubric, llm), None
        except ValueError as exc:
            error = str(exc)
    return None, f"LLM did not return valid feedback after {attempts} attempts: {error}"


def answer_question(
    audio_path: str | Path, question: str, pipeline: Pipeline
) -> AnswerResult:
    """Transcribe, detect terms, measure fluency and get feedback for one answer."""
    transcript = pipeline.transcribe(audio_path)
    text = transcript.final_text

    detections = pipeline.detector.detect(text)
    correction = pipeline.corrector.correct(text, detections)
    report = build_report(text, detections, compute_fluency(transcript.words))
    feedback, feedback_error = assess_with_retry(
        question, render_report(report), pipeline.llm
    )

    return AnswerResult(
        question=question,
        report=report,
        correction=correction,
        feedback=feedback,
        feedback_error=feedback_error,
        config=pipeline.config,
    )
