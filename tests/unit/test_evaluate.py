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
