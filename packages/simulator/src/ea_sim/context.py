"""Contexte économique : calendrier, saisonnalité et taux de change USD/CDF."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SimulationConfig
from .rng import stream


@dataclass(frozen=True)
class Context:
    dates: pd.DatetimeIndex
    weekday: np.ndarray
    month: np.ndarray
    is_holiday: np.ndarray
    is_open: np.ndarray
    is_month_end: np.ndarray
    fx: np.ndarray  # CDF pour 1 USD
    demand_calendar: np.ndarray  # tendance × saison × jour de semaine

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def index_of(self, day: object) -> int | None:
        """Indice du jour dans l'horizon, ou None s'il est en dehors."""
        offset = (pd.Timestamp(day) - self.dates[0]).days
        return offset if 0 <= offset < self.n_days else None


def build_context(config: SimulationConfig) -> Context:
    start = pd.Timestamp(config.start_date)
    end = start + pd.DateOffset(months=config.months) - pd.Timedelta(days=1)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    weekday = dates.day_of_week.to_numpy()
    month = dates.month.to_numpy()

    holidays = {(h.month, h.day) for h in config.calendar.holidays}
    is_holiday = np.array([(d.month, d.day) in holidays for d in dates])
    is_open = ~is_holiday & ~np.isin(weekday, config.calendar.closed_weekdays)

    # Marche aléatoire logarithmique avec dérive, volatilité et chocs.
    economy = config.economy
    noise = stream(config.seed, "fx").standard_normal(n)
    steps = economy.fx_annual_drift / 365 + economy.fx_daily_volatility * noise
    steps[0] = 0.0
    for shock in economy.fx_shocks:
        offset = (pd.Timestamp(shock.date) - start).days
        if 0 <= offset < n:
            steps[offset] += np.log1p(shock.change)
    fx = np.round(economy.fx_usd_cdf_start * np.exp(np.cumsum(steps)), 4)

    demand = config.demand
    season = np.ones(n)
    for peak in demand.yearly_peaks:
        season[month == peak.month] *= peak.factor
    trend = (1 + demand.annual_growth) ** (np.arange(n) / 365)
    weekly = np.asarray(demand.weekly_pattern)[weekday]

    return Context(
        dates=dates,
        weekday=weekday,
        month=month,
        is_holiday=is_holiday,
        is_open=is_open,
        is_month_end=np.asarray(dates.is_month_end),
        fx=fx,
        demand_calendar=trend * season * weekly,
    )
