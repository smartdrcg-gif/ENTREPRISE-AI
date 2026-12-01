import numpy as np
import pytest
from ea_learning.conformal import quantile
from ea_learning.features import rolling_mean, same_weekday, take
from ea_learning.metrics import scores, value_added
from ea_learning.tasks.cash import collection_curve


def test_rolling_mean_uses_only_the_past():
    values = np.arange(10, dtype=float)[:, None]
    result = rolling_mean(values, 3)[:, 0]
    assert np.isnan(result[:2]).all()
    assert result[2] == 1 and result[9] == 8


def test_take_before_start_is_missing():
    values = np.arange(6, dtype=float).reshape(3, 2)
    result = take(values, np.array([-1, 2]), np.array([0, 1]))
    assert np.isnan(result[0]) and result[1] == 5


@pytest.mark.parametrize("horizon", [1, 6, 7, 8, 14, 90])
def test_same_weekday_is_known_at_origin(horizon):
    values = np.arange(400, dtype=float)[:, None]
    origin = np.array([200])
    last, mean = same_weekday(values, origin, np.array([horizon]), np.array([0]), weeks=4)
    day = int(last[0])
    assert day <= 200 and day > 200 - 7
    assert (200 + horizon - day) % 7 == 0
    assert mean[0] == day - 10.5


def test_scores():
    result = scores(np.array([10.0, 10.0]), np.array([12.0, 6.0]))
    assert result["mae"] == 3 and result["wape"] == pytest.approx(0.3)
    assert result["bias"] == -1
    assert value_added(1.0, 2.0) == 0.5
    with pytest.raises(ValueError):
        scores(np.array([1.0]), np.array([np.nan]))


def test_conformal_quantile_rank():
    errors = np.arange(1, 10, dtype=float)
    assert quantile(errors, 0.8) == 8
    assert quantile(errors, 0.99) == 9
    with pytest.raises(ValueError):
        quantile(np.array([]), 0.8)


def test_conformal_coverage_on_exchangeable_errors():
    rng = np.random.default_rng(0)
    calibration, test = np.abs(rng.standard_normal((2, 20_000)))
    for level in (0.8, 0.95):
        assert np.mean(test <= quantile(calibration, level)) == pytest.approx(level, abs=0.01)


def test_collection_curve_handles_open_invoices():
    # Deux factures payées à 10 jours, deux encore ouvertes à 30 jours.
    age = np.array([10, 10, 30, 30])
    paid = np.array([True, True, False, False])
    curve = collection_curve(age, paid, np.ones(4))
    assert curve[9] == 0 and curve[10] == pytest.approx(0.5)
    assert curve[-1] == pytest.approx(0.5)
    # Une facture récente non payée ne fait pas baisser la courbe aux âges non atteints.
    younger = collection_curve(np.array([10, 5]), np.array([True, False]), np.ones(2))
    assert younger[10] == 1
