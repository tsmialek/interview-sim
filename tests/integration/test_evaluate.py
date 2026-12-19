import pytest

from evaluate import evaluate_run, metrics_table, pipeline_duration_s
from log_runs import FileRunRepository, TranscribeArtifact
from project_data import ProjectRepository


@pytest.fixture
def evaluated_setup(tmp_path, make_data_dir, get_default_run, default_run_config):
    """Run with two recordings: rec_201 (Jira, known) and rec_203 (Jenkins, hidden)."""
    data_dir = make_data_dir()
    transcripts = data_dir / "transcripts"
    transcripts.joinpath("rec_201.txt").write_text(
        "pracuję w {Jirze|Jira}", encoding="utf-8"
    )
    transcripts.joinpath("rec_203.txt").write_text(
        "buduję na {Jenkinsie|Jenkins}", encoding="utf-8"
    )
    (data_dir / "hidden_terms.txt").write_text("Jenkins\n", encoding="utf-8")

    run_repo = FileRunRepository(tmp_path / "runs")
    config_id = run_repo.save_config(default_run_config)
    run = get_default_run.model_copy(
        update={"rec_ids": ["rec_201", "rec_203"], "config_id": config_id}
    )
    run_repo.save_run(run)
    (tmp_path / "runs" / run.run_id).mkdir()
    for rec_id, text in [("rec_201", "pracuję w jirze"), ("rec_203", "buduję na dżenkinsie")]:
        run_repo.save_artifact(
            run.run_id,
            TranscribeArtifact(rec_id=rec_id, final_text=text, words=[], transcribe_s=2.0),
        )

    return run, run_repo, ProjectRepository(data_dir)


def test_evaluate_run_saves_one_row_per_recording(evaluated_setup):
    run, run_repo, project_repo = evaluated_setup

    evaluate_run(run.run_id, run_repo, project_repo)

    saved = {result.rec_id: result for result in run_repo.get_results(run.run_id)}
    assert set(saved) == {"rec_201", "rec_203"}
    assert (saved["rec_201"].terms_known, saved["rec_201"].form_hits_known) == (1, 1)
    assert (saved["rec_203"].terms_hidden, saved["rec_203"].hits_hidden) == (1, 0)
    assert saved["rec_201"].word_errors == 0
    assert saved["rec_201"].duration_s == 2.0


def test_evaluate_run_twice_raises_and_keeps_rows(evaluated_setup):
    run, run_repo, project_repo = evaluated_setup
    evaluate_run(run.run_id, run_repo, project_repo)

    with pytest.raises(ValueError, match="already evaluated"):
        evaluate_run(run.run_id, run_repo, project_repo)
    assert len(run_repo.get_results(run.run_id)) == 2


def test_evaluate_run_missing_reference_saves_nothing(evaluated_setup):
    run, run_repo, project_repo = evaluated_setup
    (project_repo._transcripts_folder / "rec_203.txt").unlink()

    with pytest.raises(ValueError, match="rec_203"):
        evaluate_run(run.run_id, run_repo, project_repo)
    assert run_repo.get_results(run.run_id) == []


def test_evaluate_run_failed_run_raises(evaluated_setup):
    run, run_repo, project_repo = evaluated_setup
    failed = run.model_copy(update={"run_id": "failed", "status": "failed"})
    run_repo.save_run(failed)

    with pytest.raises(ValueError, match="status"):
        evaluate_run("failed", run_repo, project_repo)


def test_metrics_table_shows_variant_and_config_of_each_run(
    evaluated_setup, default_run_config
):
    run, run_repo, project_repo = evaluated_setup
    evaluate_run(run.run_id, run_repo, project_repo)

    table = metrics_table([run.run_id], run_repo)

    row = table.loc[run.run_id]
    assert row["variant"] == default_run_config.variant
    assert row["config_id"] == run.config_id
    assert row["recordings"] == 2


def test_metrics_table_run_without_saved_config_raises(evaluated_setup):
    run, run_repo, _ = evaluated_setup
    orphan = run.model_copy(update={"run_id": "orphan", "config_id": "missing"})
    run_repo.save_run(orphan)

    with pytest.raises(ValueError, match="Config missing"):
        metrics_table(["orphan"], run_repo)


def add_child_run(run, run_repo, run_id, transcribe_s):
    """A run reading its text from `run` (like variant 3 from variant 2)."""
    child = run.model_copy(update={"run_id": run_id, "source_run_id": run.run_id})
    run_repo.save_run(child)
    (run_repo.runs_folder / run_id).mkdir()
    for rec_id in run.rec_ids:
        source = run_repo.get_artifact(run.run_id, rec_id)
        run_repo.save_artifact(
            run_id, source.model_copy(update={"transcribe_s": transcribe_s})
        )
    return child


def test_pipeline_duration_adds_source_runs(evaluated_setup):
    run, run_repo, project_repo = evaluated_setup
    child = add_child_run(run, run_repo, "child", transcribe_s=0.5)
    evaluate_run(run.run_id, run_repo, project_repo)
    evaluate_run(child.run_id, run_repo, project_repo)

    # source: 2 recordings x 2.0 s, child: 2 x 0.5 s
    assert pipeline_duration_s(run.run_id, run_repo) == 4.0
    assert pipeline_duration_s(child.run_id, run_repo) == 5.0
    table = metrics_table([child.run_id], run_repo)
    assert table.loc[child.run_id, "pipeline_duration_s"] == 5.0
    assert table.loc[child.run_id, "duration_s"] == 1.0


def test_pipeline_duration_is_none_when_source_run_not_evaluated(evaluated_setup):
    run, run_repo, project_repo = evaluated_setup
    child = add_child_run(run, run_repo, "child", transcribe_s=0.5)
    evaluate_run(child.run_id, run_repo, project_repo)

    assert pipeline_duration_s(child.run_id, run_repo) is None


def test_pipeline_duration_raises_when_source_run_missing(evaluated_setup):
    run, run_repo, project_repo = evaluated_setup
    orphan = run.model_copy(update={"run_id": "orphan", "source_run_id": "gone"})
    run_repo.save_run(orphan)
    (run_repo.runs_folder / "orphan").mkdir()
    for rec_id in run.rec_ids:
        run_repo.save_artifact("orphan", run_repo.get_artifact(run.run_id, rec_id))
    evaluate_run("orphan", run_repo, project_repo)

    with pytest.raises(ValueError, match="gone"):
        pipeline_duration_s("orphan", run_repo)
