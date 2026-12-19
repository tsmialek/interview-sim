import pytest

from evaluate_fluency import FluencyRow, count_reference_fillers, summarize
from fluency import FluencyParams


def row(predicted: float, reference: float, rec_id: str = "rec") -> FluencyRow:
    """Build a row of a one-minute recording (per-minute rate = count)."""
    return FluencyRow(
        rec_id=rec_id,
        duration_s=60.0,
        predicted_per_min=predicted,
        reference_fillers=int(reference),
        reference_per_min=reference,
    )


# ---------- count_reference_fillers ----------


@pytest.mark.parametrize(
    "reference, expected",
    [
        ("yyy jeśli chodzi o {Vocare|Vocare}, eee mmm.", 3),
        ("Yyy, pracowałem w {Jirze|Jira}.", 1),  # case and punctuation
        ("yyyy i eeee", 2),  # stretched variants, as in is_filler
        ("pracowałem w {Jirze|Jira} i {Redisie|Redis}", 0),
        ("", 0),
    ],
)
def test_count_reference_fillers(reference, expected):
    assert count_reference_fillers(reference, FluencyParams()) == expected


def test_count_reference_fillers_uses_params_fillers():
    params = FluencyParams(fillers={"hmm"})

    assert count_reference_fillers("hmm yyy eee hmm", params) == 2


# ---------- summarize ----------


def test_summarize_computes_mae_bias_and_means():
    rows = [row(10, 12), row(6, 5), row(8, 9)]

    summary = summarize(rows)

    assert summary.n == 3
    assert summary.mae == pytest.approx((2 + 1 + 1) / 3)
    assert summary.mean_predicted == pytest.approx(8)
    assert summary.mean_reference == pytest.approx(26 / 3)
    assert summary.bias == pytest.approx(8 - 26 / 3)


def test_summarize_bias_is_positive_when_rule_overcounts():
    summary = summarize([row(12, 10), row(7, 6)])

    assert summary.bias == pytest.approx(1.5)
    assert summary.mae == pytest.approx(1.5)


def test_summarize_spearman_is_one_for_the_same_order():
    # different values, same ranking
    summary = summarize([row(10, 12), row(6, 5), row(8, 9)])

    assert summary.spearman == pytest.approx(1.0)


def test_summarize_spearman_is_minus_one_for_reversed_order():
    summary = summarize([row(10, 5), row(6, 12), row(8, 9)])

    assert summary.spearman == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "rows",
    [
        [row(10, 12)],  # one recording
        [row(8, 12), row(8, 5), row(8, 9)],  # constant predictions
        [row(10, 7), row(6, 7), row(8, 7)],  # constant reference
    ],
)
def test_summarize_spearman_is_none_when_undefined(rows):
    assert summarize(rows).spearman is None


def test_summarize_raises_for_no_rows():
    with pytest.raises(ValueError):
        summarize([])
