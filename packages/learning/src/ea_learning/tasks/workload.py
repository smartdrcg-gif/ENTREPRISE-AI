"""AI-RH-001 : heures de travail nouvelles par service, par site et par jour.

La cible exclut le travail reporté (backlog), qui dépend du planning lui-même.
"""

import numpy as np
import pandas as pd

from ..config import LearningConfig
from ..dataset import Candidate, Dataset
from ..features import (
    calendar_features,
    daily_matrix,
    grid,
    rolling_mean,
    same_weekday,
    take,
)
from ..source import Source

WARMUP_DAYS = 56


def build(source: Source, config: LearningConfig, future_days: int = 0) -> Dataset:
    """`future_days` prolonge le calendrier : les lignes visant ces jours ont y vide."""
    task = config.tasks["workload"]
    observed = source.days
    days = pd.date_range(observed[0], periods=len(observed) + future_days, freq="D")
    workload = source["workload_day"]
    keys = ["site_id", "department_id"]
    series = pd.MultiIndex.from_frame(workload[keys].drop_duplicates().sort_values(keys))
    hours = daily_matrix(workload, days, keys, "new_hours", series)
    hours = np.where(np.arange(len(days))[:, None] < len(observed), hours, np.nan)

    sites = sorted(source["site"]["site_id"])
    units = (
        source["sales_line"]
        .pivot_table(index="date", columns="site_id", values="quantity", aggfunc="sum")
        .reindex(index=days, columns=sites)
        .fillna(0)
        .to_numpy(dtype=float)
    )
    departments = sorted(source["department"]["department_id"])
    units = np.where(np.arange(len(days))[:, None] < len(observed), units, np.nan)
    series_site = np.array([sites.index(a) for a, _ in series])
    series_department = np.array([departments.index(b) for _, b in series])

    if future_days:
        # Prévision : depuis le dernier jour connu, tous les jours demandés.
        origin = len(observed) - 1
        o, s, h = grid(len(days), len(series), list(range(1, future_days + 1)), len(days), origin)
    else:
        o, s, h = grid(len(days), len(series), task.horizons, task.origin_stride, WARMUP_DAYS)
    t = o + h
    site = series_site[s]

    columns: dict[str, np.ndarray] = {
        "series_id": np.array([f"{a}/{b}" for a, b in series])[s],
        "origin": days[o],
        "target": days[t],
        "horizon": h,
        "y": hours[t, s],
        "site_code": site,
        "department_code": series_department[s],
    }
    for lag in (0, 1, 6):
        columns[f"lag_{lag}"] = take(hours, o - lag, s)
    for window in (7, 28):
        columns[f"mean_{window}"] = take(rolling_mean(hours, window), o, s)
    last, mean = same_weekday(hours, o, h, s, weeks=4)
    columns["same_weekday_last"] = last
    columns["same_weekday_mean_4"] = mean
    columns["last_year"] = take(hours, t - 364, s)
    # Ventes attendues : même jour de semaine sur les quatre dernières semaines.
    columns["expected_units"] = same_weekday(units, o, h, site, weeks=4)[1]
    columns["units_mean_7"] = take(rolling_mean(units, 7), o, site)
    columns["units_last_year"] = take(units, t - 364, site)
    columns |= calendar_features(days[t], config.calendar.holidays)

    frame = pd.DataFrame(columns)
    features = [c for c in frame.columns if c not in ("series_id", "origin", "target", "y")]
    return Dataset(
        code="AI-RH-001",
        label="Charge de travail par service",
        unit="heures / jour",
        frame=frame,
        features=features,
        categorical=["site_code", "department_code"],
        baselines=[
            Candidate("naïf saisonnier", column="same_weekday_last"),
            Candidate("moyenne même jour (4 semaines)", column="same_weekday_mean_4"),
        ],
        candidates=[
            Candidate("régression", model="ridge", params="ridge"),
            Candidate("LightGBM global", model="lightgbm", params="lightgbm"),
        ],
        non_negative=True,
    )
