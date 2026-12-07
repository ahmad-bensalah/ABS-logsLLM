import pytest

from metrics import compute_metrics, parse_prediction


@pytest.mark.parametrize("text, expected", [
    ("The sequence is anomalous.", 1),
    ("The sequence is normal.", 0),
    ("Anomalous", 1),          # capitalised: the old code counted this as normal
    ("NORMAL<|end_of_text|>", 0),
    ("normal, not anomalous", 0),  # first word wins
    ("I cannot tell", None),
    ("abnormality", None),     # whole words only
])
def test_parse_prediction(text, expected):
    assert parse_prediction(text) == expected


def test_compute_metrics_counts_and_scores():
    m = compute_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["accuracy"] == 0.5
    assert (m["n_anomalous"], m["n_normal"]) == (2, 2)


def test_unparsed_answers_count_as_normal():
    m = compute_metrics([1, 0], [None, None])
    assert m["n_unparsed"] == 2
    assert m["n_pred_normal"] == 2
    assert m["recall"] == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics([1, 0, 1], [1, 0])
