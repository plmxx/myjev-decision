import json

import numpy as np
import pytest

from myjev.calibration import (
    CALIBRATION_FILE,
    apply_temperature,
    fit_temperature,
    load_temperature,
    save_temperature,
)


def synthetic(true_temperature: float, rows: int = 4000, seed: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Logits whose labels are drawn from softmax(logits / true_temperature)."""
    rng = np.random.default_rng(seed)
    logits, targets = [], []
    for _ in range(rows):
        row = rng.normal(0.0, 3.0, size=4)
        probs = apply_temperature(row, true_temperature)
        label = rng.choice(4, p=probs)
        logits.append(row)
        targets.append(np.eye(4)[label])
    return logits, targets


def test_fit_recovers_the_temperature_of_overconfident_logits():
    logits, targets = synthetic(true_temperature=2.0)
    assert fit_temperature(logits, targets) == pytest.approx(2.0, rel=0.1)


def test_fit_recovers_the_temperature_of_underconfident_logits():
    logits, targets = synthetic(true_temperature=0.5)
    assert fit_temperature(logits, targets) == pytest.approx(0.5, rel=0.1)


def test_fit_handles_rows_with_different_option_counts():
    logits = [np.array([2.0, 0.0]), np.array([3.0, 0.0, -1.0])]
    targets = [np.array([1.0, 0.0]), np.array([0.0, 1.0, 0.0])]
    assert fit_temperature(logits, targets) > 0


def test_fit_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        fit_temperature([], [])


def test_fit_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="options"):
        fit_temperature([np.array([1.0, 2.0])], [np.array([1.0, 0.0, 0.0])])


def test_apply_temperature_does_not_mutate_logits():
    logits = np.array([1.0, 2.0])
    apply_temperature(logits, 3.0)
    np.testing.assert_array_equal(logits, [1.0, 2.0])


def test_temperature_round_trips_through_the_adapter_directory(tmp_path):
    save_temperature(tmp_path, 1.7, details={"rows": 10})
    assert load_temperature(tmp_path) == pytest.approx(1.7)
    assert json.loads((tmp_path / CALIBRATION_FILE).read_text())["rows"] == 10


def test_missing_calibration_file_means_no_temperature(tmp_path):
    assert load_temperature(tmp_path) is None
    assert load_temperature(None) is None


def test_invalid_stored_temperature_is_rejected(tmp_path):
    (tmp_path / CALIBRATION_FILE).write_text(json.dumps({"temperature": -1}))
    with pytest.raises(ValueError, match="temperature"):
        load_temperature(tmp_path)
