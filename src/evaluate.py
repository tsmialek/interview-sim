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
from log_runs import (
    Artifact,
    Detection,
    ReplaceArtifact,
    Replacement,
    RunRepository,
    RunResults,
)
from project_data import ProjectRepository
from utils import ratio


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
    valid_replacements: int
    false_replacements: int
    duration_s: float
    detection_recall: float | None
    detection_recall_hidden: float | None
    detection_precision: float | None
    detection_f1: float | None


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
        replacements = get_replacements(artifact)
        detections = get_detections(artifact)
        reference_text, reference_terms = parse_reference(
            project_repo.get_reference(rec_id)
        )
        counts = calculate_metrics(
            hypothesis=artifact.final_text,
            parsed_reference_text=reference_text,
            reference_terms=reference_terms,
            hidden_terms=hidden_terms,
            detections=detections,
            replacements=replacements,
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


def get_replacements(artifact: Artifact) -> list[Replacement]:
    """Get term replacements from run artifact"""
    if isinstance(artifact, ReplaceArtifact):
        return artifact.replacements
    return []


def get_detections(artifact: Artifact) -> list[Detection] | None:
    """Get term detections from run artifact"""
    if isinstance(artifact, ReplaceArtifact):
        return artifact.detections
    return None


def summarize(run_id: str, results: list[RunResults]) -> RunMetrics:
    """Metrics of a run from its results.csv rows: counts summed, then divided."""
    if not results:
        raise ValueError(f"No results for run {run_id}; run evaluate_run first")

    def total(field: str) -> int | None:
        values = [getattr(result, field) for result in results]
        values_is_none = [v is None for v in values]
        if all(values_is_none):
            return None
        elif any(values_is_none):
            raise ValueError(
                f"Run {run_id}: missing values for some of the recordings. Check and evaluate again"
            )
        return sum(getattr(result, field) for result in results)

    terms_known = total("terms_known")
    terms_hidden = total("terms_hidden")
    if terms_known is None or terms_hidden is None:
        raise ValueError(
            f"Run {run_id}: terms_hidden and terms_known can't be None to summarize a Run"
        )

    terms_total = terms_known + terms_hidden
    detected_known = total("detected_known")
    detected_hidden = total("detected_hidden")
    false_detections = total("false_detections")
    if (
        detected_known is not None
        and detected_hidden is not None
        and false_detections is not None
    ):
        detections_total = detected_known + detected_hidden + false_detections
        detection_precision = ratio(detected_known + detected_hidden, detections_total)
        detection_recall = ratio(detected_known + detected_hidden, terms_total)
        detection_recall_hidden = ratio(detected_hidden, terms_hidden)
        if detection_precision is None or detection_recall is None:
            detection_f1 = None
        else:
            detection_f1 = ratio(
                2 * detection_precision * detection_recall,
                detection_precision + detection_recall,
            )

    else:
        detection_precision = None
        detection_recall = None
        detection_recall_hidden = None
        detection_f1 = None

    false_replacements = total("false_replacements")
    total_replacements = total("total_replacements")
    if false_replacements is None or total_replacements is None:
        raise ValueError(f"Run {run_id}: false and total replacements can't be None")

    valid_replacements = total_replacements - false_replacements

    return RunMetrics(
        run_id=run_id,
        recordings=len(results),
        cer=ratio(total("char_errors"), total("ref_chars")),
        wer=ratio(total("word_errors"), total("ref_words")),
        recall_known=ratio(total("hits_known"), total("terms_known")),
        form_accuracy_known=ratio(total("form_hits_known"), total("terms_known")),
        recall_hidden=ratio(total("hits_hidden"), total("terms_hidden")),
        form_accuracy_hidden=ratio(total("form_hits_hidden"), total("terms_hidden")),
        terms_known=terms_known,
        terms_hidden=terms_hidden,
        false_replacements=false_replacements,
        valid_replacements=valid_replacements,
        duration_s=sum(result.duration_s for result in results),
        detection_recall=detection_recall,
        detection_recall_hidden=detection_recall_hidden,
        detection_precision=detection_precision,
        detection_f1=detection_f1,
    )


def pipeline_duration_s(run_id: str, run_repo: RunRepository) -> float | None:
    """Time of the whole pipeline that produced this run's text.

    ``duration_s`` of a run is the time of its own step only (dictionary in
    variant 3: ~0.06 s). This adds the steps it built on by following
    ``source_run_id`` down to the run that has none (Whisper in variant 1/2):
    variant 3 = dictionary + Whisper with hotwords. None when a run in the
    chain has no results yet (evaluate it first), because a partial sum would
    look like a fast pipeline. Raises ValueError when a run in the chain is
    missing.
    """
    total = 0.0
    current: str | None = run_id
    seen: set[str] = set()
    while current is not None:
        if current in seen:
            raise ValueError(f"source_run_id chain of {run_id} loops at {current}")
        seen.add(current)

        run = run_repo.get_run(current)
        if run is None:
            raise ValueError(f"Run {current} not found (source chain of {run_id})")
        results = run_repo.get_results(current)
        if not results:
            return None
        total += sum(result.duration_s for result in results)
        current = run.source_run_id
    return total


def metrics_table(run_ids: list[str], run_repo: RunRepository) -> pd.DataFrame:
    """One row per run for comparing variants in the notebook.

    The first columns say what was run (variant, config_id, source_run_id,
    started_at) and how long the whole pipeline took (pipeline_duration_s, see
    pipeline_duration_s; duration_s further on is the run's own step), the rest
    are the RunMetrics of that run. Raises ValueError when a run or its config
    is missing.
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
                "pipeline_duration_s": pipeline_duration_s(run_id, run_repo),
                **metrics.model_dump(exclude={"run_id"}),
            }
        )
    return pd.DataFrame(rows).set_index("run_id")
