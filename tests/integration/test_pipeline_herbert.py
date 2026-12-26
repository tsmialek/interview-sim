import pytest

from constants import MODEL_DIR
from pipeline import load_pipeline, read_pipeline_config
from project_data import ProjectRepository

MODEL_PULLED = (MODEL_DIR / "herbert-terms" / "config.json").exists()


class NoLlm:
    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        raise AssertionError("not called in this test")


@pytest.mark.skipif(not MODEL_PULLED, reason="run: dvc pull models/herbert-terms.dvc")
def test_committed_config_builds_gated_detector_with_real_model():
    pipeline = load_pipeline(
        read_pipeline_config(),
        ProjectRepository(),
        load_transcriber=lambda whisper_config: lambda path: None,
        make_llm=lambda model: NoLlm(),
    )

    detections = pipeline.detector.detect("pracowałem w dżirze i w redisie")

    # Redis is a hidden term: in variant 5a only HerBERT found it; the pipeline
    # uses the full dictionary, so the dictionary finds it and HerBERT confirms
    assert pipeline.detector.name == "dictionary+herbert"
    assert [(d.text, d.base_term, d.source) for d in detections] == [
        ("dżirze", "Jira", "dictionary+herbert"),
        ("redisie", "Redis", "dictionary+herbert"),
    ]
