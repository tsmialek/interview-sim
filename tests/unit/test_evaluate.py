import pytest

from evaluate import summarize


def test_summarize_recall_three_occurrences_one_hit(make_run_results):
    result = make_run_results("run", "rec_1").model_copy(
        update={"terms_known": 3, "hits_known": 1, "form_hits_known": 1}
    )

    metrics = summarize("run", [result])

    assert metrics.recall_known == pytest.approx(1 / 3)
    assert metrics.form_accuracy_known == pytest.approx(1 / 3)


def test_summarize_sums_counts_before_dividing(make_run_results):
    # averaging per-recording CER would give (0.5 + 0.0) / 2 = 0.25
    short = make_run_results("run", "rec_1").model_copy(
        update={"ref_chars": 10, "char_errors": 5}
    )
    long = make_run_results("run", "rec_2").model_copy(
        update={"ref_chars": 90, "char_errors": 0}
    )

    metrics = summarize("run", [short, long])

    assert metrics.cer == pytest.approx(5 / 100)
    assert metrics.recordings == 2


def test_summarize_without_hidden_terms_gives_none(make_run_results):
    result = make_run_results("run", "rec_1").model_copy(
        update={"terms_hidden": 0, "hits_hidden": 0, "form_hits_hidden": 0}
    )

    metrics = summarize("run", [result])

    assert metrics.recall_hidden is None
    assert metrics.form_accuracy_hidden is None


def test_summarize_without_results_raises():
    with pytest.raises(ValueError, match="evaluate_run"):
        summarize("run", [])


def test_summarize_detection_rows_equal_None_for_non_detection_variants(
    make_run_results,
):
    metrics = summarize("run", [make_run_results("run", "rec_1")])

    assert metrics.detection_f1 is None
    assert metrics.detection_precision is None
    assert metrics.detection_recall is None
    assert metrics.detection_recall_hidden is None


def test_summarize_detection_metrics_sums_counts_before_dividing(make_run_results):
    detection_fields = {
        "terms_hidden": 0,
        "detected_hidden": 0,
        "terms_known": 2,
    }
    run_results = [
        make_run_results("run_1", "rec_1").model_copy(
            update={**detection_fields, "detected_known": 2, "false_detections": 1}
        ),
        make_run_results("run_1", "rec_2").model_copy(
            update={**detection_fields, "detected_known": 1, "false_detections": 0}
        ),
    ]

    metrics = summarize("run_1", run_results)

    # TP = 2 + 1 = 3, FP = 1 + 0 = 1, reference terms = 2 + 2 = 4
    assert metrics.detection_precision == pytest.approx(0.75)  # 3 / (3 + 1)
    assert metrics.detection_recall == pytest.approx(0.75)  # 3 / 4
    assert metrics.detection_recall_hidden is None  # 0 hidden terms -> 0 / 0
    assert metrics.detection_f1 == pytest.approx(0.75)  # 2 * p * r / (p + r)


def test_summarize_detection_recall_hidden_sums_counts_before_dividing(
    make_run_results,
):
    detection_fields = {
        "terms_hidden": 2,
        "terms_known": 0,
        "detected_known": 0,
    }
    run_results = [
        make_run_results("run_1", "rec_1").model_copy(
            update={**detection_fields, "detected_hidden": 2, "false_detections": 1}
        ),
        make_run_results("run_1", "rec_2").model_copy(
            update={**detection_fields, "detected_hidden": 1, "false_detections": 0}
        ),
    ]

    metrics = summarize("run_1", run_results)

    # TP = 2 + 1 = 3, FP = 1 + 0 = 1, reference terms = 2 + 2 = 4
    assert metrics.detection_precision == pytest.approx(0.75)  # 3 / (3 + 1)
    assert metrics.detection_recall == pytest.approx(0.75)  # 3 / 4
    assert metrics.detection_recall_hidden == pytest.approx(0.75)  # 3 / 4
    assert metrics.detection_f1 == pytest.approx(0.75)  # 2 * p * r / (p + r)


def test_summarize_throws_exception_when_numbers_mix_with_None_in_RunResults(
    make_run_results,
):
    run_results = [
        make_run_results("run_1", "rec_1").model_copy(update={"detected_hidden": 1}),
        make_run_results("run_1", "rec_2").model_copy(update={"detected_hidden": None}),
    ]

    with pytest.raises(ValueError, match="run_1: missing values for some"):
        summarize("run_1", run_results)


def test_summarize_sums_replacements_properly(
    make_run_results,
):
    run_results = [
        make_run_results("run_1", "rec_1").model_copy(
            update={"false_replacements": 2, "total_replacements": 4}
        ),
        make_run_results("run_1", "rec_2").model_copy(
            update={"total_replacements": 1, "false_replacements": 0}
        ),
    ]

    metrics = summarize("run_1", run_results)
    assert metrics.valid_replacements == 3
    assert metrics.false_replacements == 2


def test_summarize_throws_exception_when_replacements_are_None(
    make_run_results,
):
    run_results = [
        make_run_results("run_1", "rec_1").model_copy(
            update={"false_replacements": None}
        ),
        make_run_results("run_1", "rec_2").model_copy(
            update={"false_replacements": None}
        ),
    ]

    with pytest.raises(ValueError, match="run_1: false and total"):
        summarize("run_1", run_results)
