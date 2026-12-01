"""AI-COM-001 : unités vendues par produit et par site, de J+1 à J+90."""

import numpy as np
import pandas as pd

from ..config import LearningConfig
from ..dataset import Candidate, Dataset
from ..features import (
    calendar_features,
    daily_matrix,
    grid,
    rolling_mean,
    rolling_std,
    same_weekday,
    take,
)
from ..source import Source

# Historique minimal avant la première origine.
WARMUP_DAYS = 56


def _prices(source: Source, days: pd.DatetimeIndex, products: list[str]) -> np.ndarray:
    """Dernier prix connu chaque jour (jours × produits)."""
    table = source["price_list"].pivot_table(
        index="valid_from", columns="product_id", values="amount_usd", aggfunc="last"
    )
    table = table.reindex(table.index.union(days)).ffill()
    return table.reindex(index=days, columns=products).to_numpy(dtype=float)


def build(source: Source, config: LearningConfig, future_days: int = 0) -> Dataset:
    """`future_days` prolonge le calendrier : les lignes visant ces jours ont y vide."""
    task = config.tasks["sales"]
    observed = source.days
    days = pd.date_range(observed[0], periods=len(observed) + future_days, freq="D")
    sites = sorted(source["site"]["site_id"])
    products = sorted(source["product"]["product_id"])
    series = pd.MultiIndex.from_product([sites, products], names=["site_id", "product_id"])
    keys = ["site_id", "product_id"]
    sold = daily_matrix(source["sales_line"], days, keys, "quantity", series)
    sold = np.where(np.arange(len(days))[:, None] < len(observed), sold, np.nan)
    n_sites, n_products = len(sites), len(products)

    warehouse_site = source["warehouse"].set_index("warehouse_id")["site_id"]
    moves = source["stock_movement"].assign(site_id=lambda m: m["warehouse_id"].map(warehouse_site))
    stock = np.cumsum(daily_matrix(moves, days, keys, "quantity", series), axis=0)

    if future_days:
        origin = len(observed) - 1
        ahead = list(range(1, future_days + 1))
        o, s, h = grid(len(days), len(series), ahead, len(days), origin)
    else:
        o, s, h = grid(len(days), len(series), task.horizons, task.origin_stride, WARMUP_DAYS)
    t = o + h
    site = s // n_products
    product = s % n_products

    columns: dict[str, np.ndarray] = {
        "series_id": np.array([f"{a}/{b}" for a, b in series])[s],
        "origin": days[o],
        "target": days[t],
        "horizon": h,
        "y": sold[t, s],
    }
    columns |= {"site_code": site, "product_code": product}
    category = source["product"].set_index("product_id")["category"].reindex(products)
    columns["category_code"] = category.astype("category").cat.codes.to_numpy()[product]

    for lag in (0, 1, 6):
        columns[f"lag_{lag}"] = take(sold, o - lag, s)
    for window in (7, 28, 91):
        columns[f"mean_{window}"] = take(rolling_mean(sold, window), o, s)
    columns["std_28"] = take(rolling_std(sold, 28), o, s)
    columns["zero_share_28"] = take(rolling_mean((sold == 0).astype(float), 28), o, s)
    last, mean = same_weekday(sold, o, h, s, weeks=4)
    columns["same_weekday_last"] = last
    columns["same_weekday_mean_4"] = mean
    # Même période un an plus tôt (52 semaines), connue puisque l'horizon est < 1 an.
    columns["last_year"] = take(sold, t - 364, s)
    columns["last_year_mean_28"] = take(rolling_mean(sold, 28), np.minimum(t - 350, o), s)

    by_site = sold.reshape(len(days), n_sites, n_products).sum(axis=2)
    by_product = sold.reshape(len(days), n_sites, n_products).sum(axis=1)
    columns["site_mean_28"] = take(rolling_mean(by_site, 28), o, site)
    columns["product_mean_91"] = take(rolling_mean(by_product, 91), o, product)
    columns["stock_on_hand"] = stock[o, s]

    prices = _prices(source, days, products)
    columns["price_usd"] = prices[o, product]
    columns["price_change_365"] = prices[o, product] / take(prices, o - 365, product) - 1
    fx = source["fx_rate"].set_index("date")["rate"].reindex(days).ffill().to_numpy()
    columns["fx_rate"] = fx[o]
    columns["fx_change_28"] = fx[o] / fx[np.maximum(o - 28, 0)] - 1
    columns["fx_change_365"] = fx[o] / fx[np.maximum(o - 365, 0)] - 1
    columns |= calendar_features(days[t], config.calendar.holidays)

    frame = pd.DataFrame(columns)
    features = [c for c in frame.columns if c not in ("series_id", "origin", "target", "y")]
    return Dataset(
        code="AI-COM-001",
        label="Ventes par produit et par site",
        unit="unités / jour",
        frame=frame,
        features=features,
        categorical=["site_code", "product_code", "category_code"],
        baselines=[
            Candidate("naïf saisonnier", column="same_weekday_last"),
            Candidate("moyenne 28 jours", column="mean_28"),
            Candidate("moyenne même jour (4 semaines)", column="same_weekday_mean_4"),
        ],
        candidates=[
            Candidate("régression", model="ridge", params="ridge"),
            Candidate("LightGBM global", model="lightgbm", params="lightgbm", objective="poisson"),
        ],
        non_negative=True,
        scale_column="mean_91",
    )
