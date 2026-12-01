"""Evaluation of runs: per-recording counts (evaluate_run) and run metrics (summarize).

evaluate_run reads the artifacts of a run and the references from data/, and
appends one RunResults row per recording to results.csv. summarize turns the
rows of a run into metrics by summing the counts first and dividing once
(CER = sum of char_errors / sum of ref_chars), never by averaging per-recording
ratios, so long recordings weigh more than short ones.
"""

import pandas as pd
from pydantic import BaseModel

from calculate_metrics import calculate_metrics, parse_reference
from log_runs import Artifact, ReplaceArtifact, RunRepository, RunResults
from project_data import ProjectRepository


class RunMetrics(BaseModel):
    """Metrics of one run; a ratio is None when its denominator is 0."""

    run_id: str
    recordings: int
    cer: float | None
    wer: float | None
    recall_known: float | None
    form_accuracy_known: float | None
    recall_hidden: float | None
    form_accuracy_hidden: float | None
    terms_known: int
    terms_hidden: int
    false_replacements: int
    duration_s: float


def evaluate_run(
    run_id: str,
    run_repo: RunRepository,
    project_repo: ProjectRepository,
) -> list[RunResults]:
    """Count the metrics of every recording of a run and save them to results.csv.

    Raises ValueError when the run does not exist, did not finish with status
    "ok", or was already evaluated (results.csv is append-only, a second
    evaluation would duplicate its rows). All recordings are counted before
    anything is saved, so a missing artifact or reference saves nothing.

    Hidden terms are read from data/hidden_terms.txt at evaluation time.
    """
    run = run_repo.get_run(run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")
    if run.status != "ok":
        raise ValueError(f"Run {run_id} has status {run.status!r}, expected 'ok'")
    if run_repo.get_results(run_id):
        raise ValueError(f"Run {run_id} is already evaluated in results.csv")

    hidden_terms = project_repo.get_hidden_terms()
    results: list[RunResults] = []
    for rec_id in run.rec_ids:
        artifact = run_repo.get_artifact(run_id, rec_id)
        reference_text, reference_terms = parse_reference(
            project_repo.get_reference(rec_id)
        )
        counts = calculate_metrics(
            artifact.final_text, reference_text, reference_terms, hidden_terms
        )
        results.append(
            RunResults(
                run_id=run_id,
                rec_id=rec_id,
                duration_s=get_duration(artifact),
                **counts.model_dump(),
            )
        )

    for result in results:
        run_repo.save_results(result)
    return results


def get_duration(artifact: Artifact) -> float:
    """Processing time of the step that produced the artifact."""
    if isinstance(artifact, ReplaceArtifact):
        return artifact.replace_s
    return artifact.transcribe_s


def summarize(run_id: str, results: list[RunResults]) -> RunMetrics:
    """Metrics of a run from its results.csv rows: counts summed, then divided."""
    if not results:
        raise ValueError(f"No results for run {run_id}; run evaluate_run first")

    def total(field: str) -> int:
        return sum(getattr(result, field) for result in results)

    return RunMetrics(
        run_id=run_id,
        recordings=len(results),
        cer=_ratio(total("char_errors"), total("ref_chars")),
        wer=_ratio(total("word_errors"), total("ref_words")),
        recall_known=_ratio(total("hits_known"), total("terms_known")),
        form_accuracy_known=_ratio(total("form_hits_known"), total("terms_known")),
        recall_hidden=_ratio(total("hits_hidden"), total("terms_hidden")),
        form_accuracy_hidden=_ratio(total("form_hits_hidden"), total("terms_hidden")),
        terms_known=total("terms_known"),
        terms_hidden=total("terms_hidden"),
        false_replacements=total("false_replacements"),
        duration_s=sum(result.duration_s for result in results),
    )


def metrics_table(run_ids: list[str], run_repo: RunRepository) -> pd.DataFrame:
    """One row per run for comparing variants in the notebook.

    The first columns say what was run (variant, config_id, source_run_id,
    started_at), the rest are the RunMetrics of that run. Raises ValueError
    when a run or its config is missing.
    """
    rows = []
    for run_id in run_ids:
        run = run_repo.get_run(run_id)
        if run is None:
            raise ValueError(f"Run {run_id} not found")
        config = run_repo.get_config(run.config_id)
        if config is None:
            raise ValueError(f"Config {run.config_id} of run {run_id} not found")

        metrics = summarize(run_id, run_repo.get_results(run_id))
        rows.append(
            {
                "run_id": run_id,
                "variant": config.variant,
                "config_id": run.config_id,
                "source_run_id": run.source_run_id,
                "started_at": run.started_at,
                **metrics.model_dump(exclude={"run_id"}),
            }
        )
    return pd.DataFrame(rows).set_index("run_id")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
