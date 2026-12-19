from datetime import datetime, timezone
import json
import random

from log_runs import FileRunRepository, HerbertConfig, RunConfig
from utils import get_sha256


def test_new_run_id_returns_proper_run_id(tmp_path, mocker):
    mock_datetime = mocker.patch("log_runs.datetime")
    mock_datetime.now.return_value = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    random.seed(42)

    repo = FileRunRepository(tmp_path)
    assert repo._new_run_id() == "20260115-1200-Nbrn"


def test_generate_config_id_ommits_field_order(default_run_config, tmp_path, mocker):
    repo = FileRunRepository(tmp_path)
    expected_id = repo._generate_config_id(default_run_config)

    original_dict = RunConfig.model_dump(
        default_run_config, mode="json", exclude={"config_id", "created_at"}
    )
    reversed_dict = dict(reversed(list(original_dict.items())))
    mocker.patch.object(RunConfig, "model_dump", return_value=reversed_dict)

    assert repo._generate_config_id(default_run_config) == expected_id


def test_generate_config_id_without_herbert_keeps_id_from_before_herbert(
    default_run_config, tmp_path
):
    # configs saved before HerbertConfig existed must keep their config_id
    repo = FileRunRepository(tmp_path)
    dumped = default_run_config.model_dump(
        mode="json", exclude={"config_id", "created_at", "herbert"}
    )
    id_before_herbert = get_sha256(json.dumps(dumped, sort_keys=True), length=8)

    assert repo._generate_config_id(default_run_config) == id_before_herbert


def test_generate_config_id_changes_with_herbert_model(default_run_config, tmp_path):
    repo = FileRunRepository(tmp_path)
    herbert = HerbertConfig(
        model_path="models/herbert-terms",
        model_md5="3f4f4515f9f711339985daf237a61ff2.dir",
        aggregation_strategy="first",
        min_score=0.5,
    )
    with_v0 = default_run_config.model_copy(update={"herbert": herbert})
    with_v1 = default_run_config.model_copy(
        update={"herbert": herbert.model_copy(update={"model_md5": "other.dir"})}
    )

    ids = {
        repo._generate_config_id(default_run_config),
        repo._generate_config_id(with_v0),
        repo._generate_config_id(with_v1),
    }

    assert len(ids) == 3
