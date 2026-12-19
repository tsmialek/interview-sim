import pandas as pd
import pytest

from log_runs import (
    DictionaryConfig,
    FileRunRepository,
    HerbertConfig,
    RunConfig,
    TranscribeArtifact,
)
from run_variant import run_variant_fifth_a

# rec_1: Jira confirmed by HerBERT, Redis found by HerBERT only (hidden term)
# rec_2: "dokera" (port worker) matches the Docker alias, HerBERT does not confirm
SOURCE_TEXTS = {
    "rec_1": "pracowałem w dżirze i w redisie",
    "rec_2": "dziadek był dokerem w porcie",
}

# what the token-classification pipeline would return for each text
ENTITIES = {
    SOURCE_TEXTS["rec_1"]: [
        {"entity_group": "TERM", "score": 0.99, "word": "dżirze", "start": 13, "end": 19},
        {"entity_group": "TERM", "score": 0.99, "word": "redisie", "start": 24, "end": 31},
    ],
    SOURCE_TEXTS["rec_2"]: [],
}


class FakeProject:
    """Stands in for ProjectRepository: a two-term dictionary and a pulled model."""

    def __init__(self, model_pulled=True, model_synced=True):
        self.model_pulled = model_pulled
        self.model_synced = model_synced

    def get_dictionary(self, exclude_hidden=True):
        return pd.DataFrame(
            {
                "term": ["Jira", "Docker"],
                "aliases": [["dżira", "dżirze"], ["doker", "dokera", "dokerem"]],
            }
        )

    def get_hidden_terms(self):
        return []

    def get_dictionary_sha(self):
        return "terms-sha"

    def get_hidden_terms_sha(self):
        return "hidden-sha"

    def get_model_path(self, name):
        return f"/models/{name}" if self.model_pulled else None

    def is_model_dvc_synced(self, name):
        return self.model_synced

    def get_model_dvc_identification(self, name):
        return "model-md5.dir"


class FakeLoader:
    """Replaces load_herbert: records the config, returns a fake pipeline."""

    def __init__(self):
        self.configs = []

    def __call__(self, herbert_config):
        self.configs.append(herbert_config)
        return lambda text: ENTITIES[text]


@pytest.fixture
def repo(tmp_path):
    return FileRunRepository(tmp_path / "runs")


@pytest.fixture
def parent_config_id(repo, default_whisper_config):
    return repo.save_config(RunConfig(variant=2, whisper=default_whisper_config))


@pytest.fixture
def source_run_id(repo, parent_config_id):
    with repo.start_run(config_id=parent_config_id, split="dev", key_packages=[]) as run:
        for rec_id, text in SOURCE_TEXTS.items():
            run.save_artifact(
                TranscribeArtifact(
                    rec_id=rec_id, final_text=text, words=[], transcribe_s=1.0
                )
            )
    return run.run_id


def make_config(parent_config_id, whisper, herbert=True):
    return RunConfig(
        variant=5,
        parent_config_id=parent_config_id,
        whisper=whisper,
        dictionary=DictionaryConfig(
            terms_sha="", hidden_terms_sha="", rapidfuzz_threshold=90
        ),
        herbert=HerbertConfig(
            model_path="", model_md5="", aggregation_strategy="first", min_score=0.5
        )
        if herbert
        else None,
    )


def run_fifth_a(repo, config, project=None, loader=None, split="dev"):
    return run_variant_fifth_a(
        config,
        split,
        repo,
        project or FakeProject(),
        key_packages=[],
        load_ner=loader or FakeLoader(),
    )


def read_runs_dir(repo):
    files = [repo.runs_folder / "configs.jsonl", repo.runs_folder / "runs.jsonl"]
    return [f.read_text(encoding="utf-8") if f.exists() else "" for f in files]


def test_saves_gated_detections_and_keeps_text(
    repo, parent_config_id, source_run_id, default_whisper_config
):
    run_id = run_fifth_a(repo, make_config(parent_config_id, default_whisper_config))

    first = repo.get_artifact(run_id, "rec_1")
    assert first.final_text == SOURCE_TEXTS["rec_1"]
    assert first.replacements == []
    assert first.rejected == []
    assert [(d.text, d.position, d.base_term, d.source) for d in first.detections] == [
        ("dżirze", 13, "Jira", "dictionary+herbert"),
        ("redisie", 24, None, "herbert"),
    ]


def test_drops_dictionary_detection_not_confirmed_by_herbert(
    repo, parent_config_id, source_run_id, default_whisper_config
):
    run_id = run_fifth_a(repo, make_config(parent_config_id, default_whisper_config))

    second = repo.get_artifact(run_id, "rec_2")
    assert second.detections == []
    assert second.final_text == SOURCE_TEXTS["rec_2"]


def test_fills_in_config_and_points_to_source_run(
    repo, parent_config_id, source_run_id, default_whisper_config
):
    loader = FakeLoader()
    run_id = run_fifth_a(
        repo, make_config(parent_config_id, default_whisper_config), loader=loader
    )

    run = repo.get_run(run_id)
    saved = repo.get_config(run.config_id)
    assert run.source_run_id == source_run_id
    assert saved.variant == 5
    assert saved.whisper == default_whisper_config
    assert saved.dictionary.terms_sha == "terms-sha"
    assert saved.herbert.model_path == "models/herbert-terms"
    assert saved.herbert.model_md5 == "model-md5.dir"
    assert loader.configs == [saved.herbert]


def test_raises_when_model_differs_from_dvc_and_saves_nothing(
    repo, parent_config_id, source_run_id, default_whisper_config
):
    before = read_runs_dir(repo)
    loader = FakeLoader()

    with pytest.raises(ValueError, match="differs"):
        run_fifth_a(
            repo,
            make_config(parent_config_id, default_whisper_config),
            project=FakeProject(model_synced=False),
            loader=loader,
        )

    assert read_runs_dir(repo) == before
    assert loader.configs == []


def test_raises_when_model_not_pulled(
    repo, parent_config_id, source_run_id, default_whisper_config
):
    with pytest.raises(ValueError, match="dvc pull"):
        run_fifth_a(
            repo,
            make_config(parent_config_id, default_whisper_config),
            project=FakeProject(model_pulled=False),
        )


def test_raises_without_herbert_config(
    repo, parent_config_id, source_run_id, default_whisper_config
):
    with pytest.raises(ValueError, match="herbert"):
        run_fifth_a(
            repo, make_config(parent_config_id, default_whisper_config, herbert=False)
        )


def test_raises_without_source_run(
    repo, parent_config_id, source_run_id, default_whisper_config
):
    with pytest.raises(ValueError, match="run variant 2 first"):
        run_fifth_a(
            repo, make_config(parent_config_id, default_whisper_config), split="test"
        )
