"""Aucune information future ne doit atteindre un modèle."""

import pandas as pd
import pytest
from ea_learning.backtest import make_folds, split
from ea_learning.config import LearningConfig
from ea_learning.tasks import BUILDERS

FORBIDDEN = {
    "popularity", "purchase_weight", "purchase_probability", "is_slow_payer",
    "lead_time_mean_days", "lead_time_days", "size_weight", "hours_per_unit",
    "fixed_hours_per_day", "lost_quantity", "demand_quantity",
}  # fmt: skip


@pytest.fixture(scope="module", params=list(BUILDERS))
def task(request):
    return request.param


@pytest.fixture(scope="module")
def dataset(task, source, config):
    return BUILDERS[task](source, config)


def test_features_do_not_depend_on_the_future(task, dataset, source, config):
    """Reconstruit le jeu en coupant les données : les lignes passées ne changent pas."""
    cut = source.days[420]
    truncated = BUILDERS[task](source.until(cut), config).frame
    assert truncated["target"].max() <= cut
    key = ["series_id", "origin", "horizon"]
    full = dataset.frame[dataset.frame["target"] <= cut]
    pd.testing.assert_frame_equal(
        truncated.sort_values(key, ignore_index=True),
        full.sort_values(key, ignore_index=True),
        check_dtype=False,
        rtol=1e-9,
    )


def test_dataset_shape(task, dataset, config):
    frame = dataset.frame
    assert not frame.duplicated(["series_id", "origin", "horizon"]).any()
    assert (frame["target"] - frame["origin"] == pd.to_timedelta(frame["horizon"], "D")).all()
    assert set(frame["horizon"]) == set(config.tasks[task].horizons)
    assert not {"y", "target", "origin"} & set(dataset.features)
    assert not FORBIDDEN & set(frame.columns)


def test_walk_forward_is_strictly_chronological(dataset, config):
    folds = make_folds(dataset.frame, config.backtest)
    assert [f.split for f in folds] == ["validation", "validation", "test"]
    first_test = folds[2].cutoff
    for fold, train, test in split(dataset.frame, folds):
        training, evaluation = dataset.frame[train], dataset.frame[test]
        assert len(training) and len(evaluation)
        assert training["target"].max() <= fold.cutoff <= evaluation["origin"].min()
        assert evaluation["origin"].max() < fold.end
        if fold.split == "validation":
            assert evaluation["target"].max() <= first_test


def test_too_short_history_is_refused(dataset, config):
    data = config.model_dump()
    data["backtest"] = {"folds": 20, "validation_folds": 10, "fold_days": 45}
    with pytest.raises(ValueError, match="historique trop court"):
        make_folds(dataset.frame, LearningConfig.model_validate(data).backtest)


def test_sales_dataset_matches_canonical(source, config):
    frame = BUILDERS["sales"](source, config).frame
    sold = source["sales_line"].groupby(["date", "site_id", "product_id"])["quantity"].sum()
    sample = frame.sample(200, random_state=0)
    for row in sample.itertuples():
        site, product = row.series_id.split("/")
        assert row.y == sold.get((row.target, site, product), 0)


def test_cash_dataset_matches_canonical(source, config):
    frame = BUILDERS["cash"](source, config).frame
    closing = source["cash_position"].groupby("date")["amount_usd"].sum()
    assert (frame["y"].to_numpy() == closing.loc[frame["target"]].to_numpy()).all()
    assert (frame["closing"].to_numpy() == closing.loc[frame["origin"]].to_numpy()).all()
    components = frame.filter(regex="^(receipts|payments|payroll|contributions|other)")
    assert (components >= -1e-6).all().all()
