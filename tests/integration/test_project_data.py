import subprocess
import sys

import pytest

from project_data import ProjectRepository


def test_get_recordings_returns_recordings_for_split_from_csv(make_data_dir):
    data_dir = make_data_dir(["rec_201", "rec_202", "rec_203", "rec_204"])
    repo = ProjectRepository(data_dir)
    result = repo.get_recordings("dev")

    assert result == [
        (data_dir / "audio" / "rec_201.wav"),
        (data_dir / "audio" / "rec_203.wav"),
    ]


def test_get_recordings_raises_value_error_if_rec_from_csv_not_in_data_folder(
    make_data_dir,
):
    data_dir = make_data_dir(["rec_201", "rec_202", "rec_204"])
    repo = ProjectRepository(data_dir)
    with pytest.raises(ValueError, match="rec_203"):
        repo.get_recordings("dev")


def test_get_reference_returns_proper_text(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)
    result = repo.get_reference("rec_1")
    assert result == "Korzystałem z {AWS|AWS} z systemów {EC2|EC2}"


def test_get_reference_raises_value_error_if_reference_transcript_not_found(
    make_data_dir,
):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)
    with pytest.raises(ValueError, match="rec_2"):
        repo.get_reference("rec_2")


def test_get_hidden_terms(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)
    result = repo.get_hidden_terms()
    assert result == ["Jira", "GitHub"]


def test_get_hotwords(make_data_dir):
    repo = ProjectRepository(make_data_dir())

    assert repo.get_hotwords() == ["Docker", "Kafka"]


def test_get_hidden_terms_raises_exception_if_file_is_missing(tmp_path):
    repo = ProjectRepository(tmp_path)
    with pytest.raises(FileNotFoundError, match="hidden_terms"):
        repo.get_hidden_terms()


def test_get_dictionary_returns_proper_DataFrame_exclude_hidden_false(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)
    terms_dict = repo.get_dictionary(exclude_hidden=False)
    row = terms_dict.loc[terms_dict["term"] == "Jira"].iloc[0].to_dict()

    assert row == {
        "term": "Jira",
        "aliases": ["dżira", "dżiry", "dżirze", "dżirą", "dżirę", "jiry", "jirze"],
        "category": "tool",
        "description": "system do zarządzania zadaniami",
    }


def test_get_dictionary_returns_proper_DataFrame_exclude_hidden_true(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)
    terms_dict = repo.get_dictionary()
    proper_row = terms_dict.loc[terms_dict["term"] == "Slack"].iloc[0].to_dict()

    assert proper_row == {
        "term": "Slack",
        "aliases": ["slak", "slaka", "slaku", "slacku", "slackiem", "slakiem"],
        "category": "tool",
        "description": "komunikator zespołowy",
    }
    assert len(terms_dict[terms_dict["term"].isin(["Jira", "GitHub"])]) == 0


def test_get_dictionary_raises_exception_if_aliases_are_empty(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)

    with open(data_dir / "terms_it.csv", "a", encoding="utf-8") as file:
        file.write("PostgreSQL,,technology,relacyjna baza danych")

    with pytest.raises(ValueError, match="PostgreSQL"):
        repo.get_dictionary()


def test_get_dictionary_raises_exception_if_terms_are_empty(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)

    with open(data_dir / "terms_it.csv", "a", encoding="utf-8") as file:
        file.write(",test|test|test,technology,relacyjna baza danych")

    with pytest.raises(ValueError, match="8"):
        repo.get_dictionary()


def test_get_dictionary_sha(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)

    first_sha = repo.get_dictionary_sha()
    second_sha_no_change = repo.get_dictionary_sha()

    with open(data_dir / "terms_it.csv", "a", encoding="utf-8") as file:
        file.write("PostgreSQL,,technology,relacyjna baza danych")
    sha_after_change = repo.get_dictionary_sha()

    with open(data_dir / "hidden_terms.txt", "a", encoding="utf-8") as file:
        file.write("Test")
    sha_after_another_file_change = repo.get_dictionary_sha()

    assert first_sha == second_sha_no_change
    assert first_sha != sha_after_change
    assert sha_after_change == sha_after_another_file_change


def test_get_hidden_terms_sha(make_data_dir):
    data_dir = make_data_dir()
    repo = ProjectRepository(data_dir)

    first_sha = repo.get_hidden_terms_sha()
    second_sha_no_change = repo.get_hidden_terms_sha()

    with open(data_dir / "hidden_terms.txt", "a", encoding="utf-8") as file:
        file.write("Test")
    sha_after_change = repo.get_hidden_terms_sha()

    with open(data_dir / "terms_it.csv", "a", encoding="utf-8") as file:
        file.write("PostgreSQL,,technology,relacyjna baza danych")
    sha_after_another_file_change = repo.get_hidden_terms_sha()

    assert first_sha == second_sha_no_change
    assert first_sha != sha_after_change
    assert sha_after_change == sha_after_another_file_change


# --- models (models/*.dvc) ---

DVC_FILE = """outs:
- md5: 3f4f4515f9f711339985daf237a61ff2.dir
  size: 500595876
  nfiles: 8
  hash: md5
  path: herbert-terms
"""


def dvc(*args, cwd):
    subprocess.run(
        [sys.executable, "-m", "dvc", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def dvc_model_dir(tmp_path):
    """models/ inside a fresh DVC project with two tracked models, m1 and m2."""
    dvc("init", "--no-scm", cwd=tmp_path)
    model_dir = tmp_path / "models"
    for name in ["m1", "m2"]:
        (model_dir / name).mkdir(parents=True)
        (model_dir / name / "weights.txt").write_text("v0", encoding="utf-8")
        dvc("add", name, cwd=model_dir)
    return model_dir


def test_get_model_path_returns_directory_of_pulled_model(tmp_path):
    (tmp_path / "herbert-terms").mkdir()
    repo = ProjectRepository(model_dir=tmp_path)

    assert repo.get_model_path("herbert-terms") == tmp_path / "herbert-terms"


def test_get_model_path_returns_none_when_model_not_pulled(tmp_path):
    (tmp_path / "herbert-terms.dvc").write_text(DVC_FILE, encoding="utf-8")
    repo = ProjectRepository(model_dir=tmp_path)

    assert repo.get_model_path("herbert-terms") is None


def test_get_model_dvc_identification_returns_md5_from_dvc_file(tmp_path):
    (tmp_path / "herbert-terms.dvc").write_text(DVC_FILE, encoding="utf-8")
    repo = ProjectRepository(model_dir=tmp_path)

    result = repo.get_model_dvc_identification("herbert-terms")

    assert result == "3f4f4515f9f711339985daf237a61ff2.dir"


def test_get_model_dvc_identification_returns_none_without_dvc_file(tmp_path):
    repo = ProjectRepository(model_dir=tmp_path)

    assert repo.get_model_dvc_identification("herbert-terms") is None


def test_get_model_dvc_identification_raises_value_error_without_md5(tmp_path):
    (tmp_path / "herbert-terms.dvc").write_text("outs: []\n", encoding="utf-8")
    repo = ProjectRepository(model_dir=tmp_path)

    with pytest.raises(ValueError, match="md5"):
        repo.get_model_dvc_identification("herbert-terms")


def test_is_model_dvc_synced_true_for_unchanged_model(dvc_model_dir):
    repo = ProjectRepository(model_dir=dvc_model_dir)

    assert repo.is_model_dvc_synced("m1") is True


def test_is_model_dvc_synced_false_after_model_changed_in_place(dvc_model_dir):
    # someone retrained into the same folder without `dvc add`
    (dvc_model_dir / "m1" / "weights.txt").write_text("v1", encoding="utf-8")
    repo = ProjectRepository(model_dir=dvc_model_dir)

    assert repo.is_model_dvc_synced("m1") is False


def test_is_model_dvc_synced_ignores_changes_in_other_dvc_data(dvc_model_dir):
    (dvc_model_dir / "m2" / "weights.txt").write_text("v1", encoding="utf-8")
    repo = ProjectRepository(model_dir=dvc_model_dir)

    assert repo.is_model_dvc_synced("m1") is True


def test_is_model_dvc_synced_raises_value_error_without_dvc_file(tmp_path):
    repo = ProjectRepository(model_dir=tmp_path)

    with pytest.raises(ValueError, match="herbert-terms.dvc"):
        repo.is_model_dvc_synced("herbert-terms")
