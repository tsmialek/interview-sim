import json

import pandas as pd
import pytest
import yaml

from constants import MODEL_DIR
from feedback import RUBRIC
from log_runs import HerbertConfig, TranscribeArtifact
from pipeline import (
    HERBERT_MODEL,
    NoCorrection,
    Pipeline,
    PipelineConfig,
    answer_question,
    assess_with_retry,
    load_pipeline,
    read_pipeline_config,
)
from detectors import DictionaryDetector
from tests.helpers import make_word

TEXT = "pracowałem w dżirze i w redisie"
QUESTION = "Opisz projekt, z którego jesteś najbardziej dumny."


def valid_response(score: int = 4) -> str:
    scores = [
        {"criterion": name, "justification": "uzasadnienie", "score": score}
        for name in RUBRIC
    ]
    return json.dumps({"scores": scores, "summary": "podsumowanie"})


class FakeLlm:
    """Returns the given responses in order and counts the calls."""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.calls = 0

    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        self.calls += 1
        return self.responses.pop(0)


class FailingLlm:
    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        raise RuntimeError("connection lost")


def fake_transcribe(audio_path) -> TranscribeArtifact:
    words = [
        make_word(" " + word, start=i * 0.5, end=i * 0.5 + 0.4)
        for i, word in enumerate(TEXT.split())
    ]
    return TranscribeArtifact(
        rec_id="rec", final_text=TEXT, words=words, transcribe_s=0.1
    )


def dictionary() -> pd.DataFrame:
    return pd.DataFrame({"term": ["Jira"], "aliases": [["dżira", "dżirze"]]})


@pytest.fixture
def config(default_whisper_config) -> PipelineConfig:
    return PipelineConfig(
        whisper=default_whisper_config,
        detector="dictionary",
        rapidfuzz_threshold=80.0,
        llm_model="test-model",
    )


@pytest.fixture
def herbert_config() -> HerbertConfig:
    return HerbertConfig(
        model_path="models/herbert-terms",
        model_md5="model-md5.dir",
        aggregation_strategy="first",
        min_score=0.5,
    )


def make_pipeline(config: PipelineConfig, llm) -> Pipeline:
    return Pipeline(
        config=config,
        transcribe=fake_transcribe,
        detector=DictionaryDetector(dictionary(), 80.0),
        corrector=NoCorrection(),
        llm=llm,
    )


# ---------- answer_question ----------


def test_answer_question_puts_terms_fluency_and_feedback_in_result(config):
    result = answer_question("rec.wav", QUESTION, make_pipeline(config, FakeLlm(valid_response())))

    assert result.question == QUESTION
    assert result.report.text == TEXT
    assert [(d.text, d.base_term) for d in result.report.terms] == [("dżirze", "Jira")]
    assert result.report.fluency.duration_s > 0
    assert result.feedback is not None
    assert {s.criterion for s in result.feedback.scores} == set(RUBRIC)
    assert result.feedback_error is None
    assert result.correction.text == TEXT
    assert result.config == config


def test_answer_question_keeps_report_when_llm_fails_twice(config):
    llm = FakeLlm("not json", "still not json")

    result = answer_question("rec.wav", QUESTION, make_pipeline(config, llm))

    assert result.feedback is None
    assert result.feedback_error is not None
    assert result.report.text == TEXT


# ---------- assess_with_retry ----------


def test_assess_with_retry_retries_once_after_invalid_json():
    llm = FakeLlm("Oto moja ocena:", valid_response())

    feedback, error = assess_with_retry(QUESTION, "raport", llm)

    assert feedback is not None
    assert error is None
    assert llm.calls == 2


def test_assess_with_retry_retries_when_criteria_do_not_match_rubric():
    missing = json.dumps({"scores": [], "summary": "podsumowanie"})
    llm = FakeLlm(missing, valid_response())

    feedback, _ = assess_with_retry(QUESTION, "raport", llm)

    assert feedback is not None
    assert llm.calls == 2


def test_assess_with_retry_gives_error_after_last_attempt():
    llm = FakeLlm("zła odpowiedź", valid_response(score=9))

    feedback, error = assess_with_retry(QUESTION, "raport", llm)

    assert feedback is None
    assert error is not None and "2 attempts" in error
    assert llm.calls == 2


def test_assess_with_retry_raises_other_errors():
    with pytest.raises(RuntimeError, match="connection lost"):
        assess_with_retry(QUESTION, "raport", FailingLlm())


# ---------- PipelineConfig ----------


def test_config_with_herbert_detector_needs_herbert_settings(default_whisper_config):
    with pytest.raises(ValueError, match="needs herbert settings"):
        PipelineConfig(
            whisper=default_whisper_config,
            detector="dictionary+herbert",
            rapidfuzz_threshold=80.0,
            llm_model="test-model",
        )


def test_committed_config_is_valid_and_pins_the_pulled_model():
    config = read_pipeline_config()

    dvc_file = yaml.safe_load((MODEL_DIR / f"{HERBERT_MODEL}.dvc").read_text())
    assert config.herbert is not None
    assert config.herbert.model_md5 == dvc_file["outs"][0]["md5"]


# ---------- load_pipeline ----------


class FakeProject:
    """Stands in for ProjectRepository: records how the dictionary was asked for."""

    def __init__(self, model_md5: str = "model-md5.dir") -> None:
        self.model_md5 = model_md5
        self.exclude_hidden: list[bool] = []

    def get_dictionary(self, exclude_hidden=True):
        self.exclude_hidden.append(exclude_hidden)
        return dictionary()

    def get_model_path(self, name):
        return f"/models/{name}"

    def is_model_dvc_synced(self, name):
        return True

    def get_model_dvc_identification(self, name):
        return self.model_md5


class Loaders:
    """Fake loaders that record what they were asked to load."""

    def __init__(self) -> None:
        self.ner_configs: list[HerbertConfig] = []
        self.llm_models: list[str] = []

    def transcriber(self, whisper_config):
        return fake_transcribe

    def ner(self, herbert_config):
        self.ner_configs.append(herbert_config)
        return lambda text: []

    def llm(self, model):
        self.llm_models.append(model)
        return FakeLlm()

    def load(self, config, project):
        return load_pipeline(
            config,
            project,
            load_transcriber=self.transcriber,
            load_ner=self.ner,
            make_llm=self.llm,
        )


def test_load_pipeline_dictionary_uses_full_dictionary_and_no_herbert(config):
    project = FakeProject()
    loaders = Loaders()

    pipeline = loaders.load(config, project)

    assert pipeline.detector.name == "dictionary"
    assert project.exclude_hidden == [False]
    assert loaders.ner_configs == []
    assert loaders.llm_models == ["test-model"]
    assert pipeline.corrector.name == "none"


def test_load_pipeline_gates_dictionary_with_herbert(config, herbert_config):
    config = config.model_copy(
        update={"detector": "dictionary+herbert", "herbert": herbert_config}
    )
    loaders = Loaders()

    pipeline = loaders.load(config, FakeProject())

    assert pipeline.detector.name == "dictionary+herbert"
    assert loaders.ner_configs == [herbert_config]


def test_load_pipeline_raises_when_model_differs_from_config(config, herbert_config):
    config = config.model_copy(
        update={"detector": "dictionary+herbert", "herbert": herbert_config}
    )
    loaders = Loaders()

    with pytest.raises(ValueError, match="update herbert.model_md5"):
        loaders.load(config, FakeProject(model_md5="retrained.dir"))
    assert loaders.ner_configs == []
