"""Evaluate the fluency rule against filler counts in reference transcripts.

For each recording of a transcription run (variant 1 or 2), compares
``hesitations_per_min`` from ``compute_fluency`` with the number of
yyy / eee / mmm per minute in the reference transcript. Both rates use the
same duration (first to last Whisper word), so only the counts differ.

With ``--ranges`` prints the fluency statistics of every recording and their
min / median / max instead; these are the reference points in the report.

Tune thresholds on dev only; run test once, at the end.

Usage (from src/):
    python evaluate_fluency.py --run-id <run_id> [--min-gap 0.4]
        [--min-stretch 4.5] [--long-pause 2] [--ranges]
"""

import argparse
from statistics import mean, median

from pydantic import BaseModel
from scipy.stats import spearmanr

from constants import RUNS_DIR
from fluency import FluencyParams, compute_fluency, is_filler
from log_runs import FileRunRepository, Run, RunRepository, TranscribeArtifact
from project_data import ProjectRepository
from report import FluencyStats

RANGE_FIELDS = (
    "words_per_min",
    "hesitations_per_min",
    "hesitation_time_ratio",
    "long_pauses",
)


class FluencyRow(BaseModel):
    """Result for one recording.

    - duration_s: answer duration from the run, used for both rates
    - predicted_per_min: hesitations_per_min of compute_fluency
    - reference_fillers: number of fillers in the reference transcript
    - reference_per_min: reference_fillers per minute of duration_s
    """

    rec_id: str
    duration_s: float
    predicted_per_min: float
    reference_fillers: int
    reference_per_min: float


class FluencySummary(BaseModel):
    """Aggregate metrics over recordings.

    - mae: mean absolute error of the per-minute rates
    - bias: mean_predicted - mean_reference (negative: the rule undercounts)
    - spearman: rank correlation; None when it is undefined (fewer than two
      recordings or a constant series)
    """

    n: int
    mae: float
    bias: float
    mean_predicted: float
    mean_reference: float
    spearman: float | None


def count_reference_fillers(reference: str, params: FluencyParams) -> int:
    """Return the number of filler tokens in a reference transcript.

    Uses the same ``is_filler`` as the fluency rule, so "yyy," counts too.
    """
    return sum(1 for token in reference.split() if is_filler(token, params))


def summarize(rows: list[FluencyRow]) -> FluencySummary:
    """Compute aggregate metrics. Raises ValueError for no rows."""
    if not rows:
        raise ValueError("No recordings to summarize.")

    predicted = [r.predicted_per_min for r in rows]
    reference = [r.reference_per_min for r in rows]
    errors = [abs(p - r) for p, r in zip(predicted, reference)]

    mean_predicted = mean(predicted)
    mean_reference = mean(reference)

    if len(rows) < 2 or len(set(predicted)) < 2 or len(set(reference)) < 2:
        rho = None
    else:
        rho = float(spearmanr(predicted, reference).statistic)

    return FluencySummary(
        n=len(rows),
        mae=mean(errors),
        bias=mean_predicted - mean_reference,
        mean_predicted=mean_predicted,
        mean_reference=mean_reference,
        spearman=rho,
    )


def get_run_or_raise(run_id: str, run_repo: RunRepository) -> Run:
    """Return the run or raise ValueError when it does not exist."""
    run = run_repo.get_run(run_id)
    if run is None:
        raise ValueError(f"Run {run_id!r} not found in the run repository.")
    return run


def fluency_stats_per_recording(
    run_id: str,
    run_repo: RunRepository,
    params: FluencyParams | None = None,
) -> dict[str, FluencyStats]:
    """Return fluency statistics of every recording of a transcription run.

    Raises ValueError when the run does not exist or is not a transcription
    run (variant 3 saves replacements, not words).
    """
    if params is None:
        params = FluencyParams()

    run = get_run_or_raise(run_id, run_repo)
    stats_by_rec: dict[str, FluencyStats] = {}

    for rec_id in run.rec_ids:
        artifact = run_repo.get_artifact(run_id, rec_id)
        if not isinstance(artifact, TranscribeArtifact):
            raise ValueError(
                f"Run {run_id!r} has no words ({type(artifact).__name__}); "
                "use a run of variant 1 or 2."
            )
        stats_by_rec[rec_id] = compute_fluency(artifact.words, params)

    return stats_by_rec


def evaluate_fluency(
    run_id: str,
    run_repo: RunRepository,
    project_repo: ProjectRepository,
    params: FluencyParams | None = None,
) -> list[FluencyRow]:
    """Compare the fluency rule with reference fillers for every recording.

    Raises ValueError like ``fluency_stats_per_recording``. Recordings with
    zero duration are skipped with a warning.
    """
    if params is None:
        params = FluencyParams()

    rows: list[FluencyRow] = []

    for rec_id, stats in fluency_stats_per_recording(run_id, run_repo, params).items():
        if stats.duration_s <= 0:
            print(f"WARNING: Skipping {rec_id}: invalid or zero duration.")
            continue

        fillers = count_reference_fillers(project_repo.get_reference(rec_id), params)
        minutes = stats.duration_s / 60

        rows.append(
            FluencyRow(
                rec_id=rec_id,
                duration_s=stats.duration_s,
                predicted_per_min=stats.hesitations_per_min,
                reference_fillers=fillers,
                reference_per_min=fillers / minutes,
            )
        )

    return rows


def print_results(rows: list[FluencyRow]) -> None:
    """Print one line per recording with its absolute error."""
    header = (
        f"{'rec_id':<20} "
        f"{'duration':>10} "
        f"{'pred/min':>10} "
        f"{'fillers':>8} "
        f"{'ref/min':>10} "
        f"{'abs error':>10}"
    )

    print(header)
    print("-" * len(header))

    for row in rows:
        error = abs(row.predicted_per_min - row.reference_per_min)
        print(
            f"{row.rec_id:<20} "
            f"{row.duration_s:>10.2f} "
            f"{row.predicted_per_min:>10.2f} "
            f"{row.reference_fillers:>8} "
            f"{row.reference_per_min:>10.2f} "
            f"{error:>10.2f}"
        )


def print_summary(summary: FluencySummary) -> None:
    """Print the aggregate metrics."""
    print("\n--- Fluency evaluation summary ---")
    print(f"Recordings:      {summary.n}")
    print(f"MAE:             {summary.mae:.3f}")
    print(f"Bias:            {summary.bias:+.3f}")
    print(f"Mean predicted:  {summary.mean_predicted:.3f}")
    print(f"Mean reference:  {summary.mean_reference:.3f}")

    if summary.spearman is None:
        print("Spearman:        N/A")
    else:
        print(f"Spearman:        {summary.spearman:.3f}")


def print_per_recording(stats_by_rec: dict[str, FluencyStats]) -> None:
    """Print the fluency statistics of every recording."""
    header = (
        f"{'rec_id':<20} "
        f"{'duration':>10} "
        f"{'WPM':>10} "
        f"{'hes/min':>10} "
        f"{'hes ratio':>10} "
        f"{'long pauses':>12}"
    )

    print("\n--- Fluency per recording ---")
    print(header)
    print("-" * len(header))

    for rec_id, stats in stats_by_rec.items():
        print(
            f"{rec_id:<20} "
            f"{stats.duration_s:>10.2f} "
            f"{stats.words_per_min:>10.2f} "
            f"{stats.hesitations_per_min:>10.2f} "
            f"{stats.hesitation_time_ratio:>10.3f} "
            f"{stats.long_pauses:>12d}"
        )


def print_ranges(stats_by_rec: dict[str, FluencyStats]) -> None:
    """Print min, median and max of every fluency statistic."""
    if not stats_by_rec:
        print("No recordings to summarize.")
        return

    header = f"{'Metric':<25} {'Min':>10} {'Median':>10} {'Max':>10}"

    print(f"\n--- Fluency ranges (n={len(stats_by_rec)}) ---")
    print(header)
    print("-" * len(header))

    for field in RANGE_FIELDS:
        values = [getattr(stats, field) for stats in stats_by_rec.values()]
        # long_pauses is a count: no decimals for min / max
        fmt = ".0f" if field == "long_pauses" else ".3f"
        print(
            f"{field:<25} "
            f"{min(values):>10{fmt}} "
            f"{median(values):>10.3f} "
            f"{max(values):>10{fmt}}"
        )


def main() -> None:
    defaults = FluencyParams()

    parser = argparse.ArgumentParser(
        description="Evaluate speech fluency against references."
    )
    parser.add_argument("--run-id", required=True, help="ID of the transcription run.")
    parser.add_argument(
        "--min-gap",
        type=float,
        default=defaults.min_gap_s,
        help="Minimum gap (s) counted as a hesitation.",
    )
    parser.add_argument(
        "--min-stretch",
        type=float,
        default=defaults.min_stretch,
        help="Minimum word stretch ratio counted as a hesitation.",
    )
    parser.add_argument(
        "--long-pause",
        type=float,
        default=defaults.long_pause_s,
        help="Gap (s) above which a pause is long.",
    )
    parser.add_argument(
        "--ranges",
        action="store_true",
        help="Print fluency statistics and their ranges instead of evaluation.",
    )
    args = parser.parse_args()

    params = FluencyParams(
        min_gap_s=args.min_gap,
        min_stretch=args.min_stretch,
        long_pause_s=args.long_pause,
    )

    run_repo = FileRunRepository(RUNS_DIR)

    try:
        run = get_run_or_raise(args.run_id, run_repo)
    except ValueError as error:
        parser.exit(1, f"ERROR: {error}\n")

    print(f"Run ID: {args.run_id}")
    print(f"Split:  {run.split}")

    if run.split != "dev":
        print(
            "WARNING: This run is not from the dev split. "
            "Do not tune parameters on test data."
        )

    print("\nFluency parameters:")
    print(params.model_dump_json(indent=2))
    print()

    try:
        if args.ranges:
            stats_by_rec = fluency_stats_per_recording(args.run_id, run_repo, params)
        else:
            rows = evaluate_fluency(
                args.run_id, run_repo, ProjectRepository(), params
            )
    except ValueError as error:
        parser.exit(1, f"ERROR: {error}\n")

    if args.ranges:
        print_per_recording(stats_by_rec)
        print_ranges(stats_by_rec)
        return

    if not rows:
        print("No valid recordings to evaluate.")
        return

    print_results(rows)
    print_summary(summarize(rows))


if __name__ == "__main__":
    main()
