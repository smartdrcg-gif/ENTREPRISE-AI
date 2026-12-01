"""Chargement et validation du fichier YAML d'un profil d'entreprise.

Aucune valeur par défaut métier n'est cachée dans le code : tout paramètre de
simulation doit figurer dans le YAML. Une clé inconnue est une erreur.
"""

from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Share = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
Count = Annotated[int, Field(ge=0)]
AtLeastOne = Annotated[int, Field(ge=1)]
DayOfMonth = Annotated[int, Field(ge=1, le=28)]
Weekday = Annotated[int, Field(ge=0, le=6)]
Channel = Literal["cash", "bank", "mpesa", "orange_money", "airtel_money"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FxShock(Strict):
    date: date
    change: Annotated[float, Field(gt=-0.9)]


class Economy(Strict):
    fx_usd_cdf_start: Positive
    fx_annual_drift: float
    fx_daily_volatility: NonNegative
    fx_shocks: list[FxShock]


class Holiday(Strict):
    month: Annotated[int, Field(ge=1, le=12)]
    day: Annotated[int, Field(ge=1, le=31)]
    name: str


class Calendar(Strict):
    closed_weekdays: list[Weekday]
    holidays: list[Holiday]


class YearlyPeak(Strict):
    month: Annotated[int, Field(ge=1, le=12)]
    factor: Positive


class Demand(Strict):
    mean_daily_units_per_product_site: Positive
    product_popularity_sigma: NonNegative
    annual_growth: Annotated[float, Field(gt=-0.9)]
    weekly_pattern: Annotated[list[NonNegative], Field(min_length=7, max_length=7)]
    yearly_peaks: list[YearlyPeak]
    fx_elasticity: float
    price_elasticity: float
    noise_sigma: NonNegative


class Catalog(Strict):
    categories: Annotated[list[str], Field(min_length=1)]
    price_usd_median: Positive
    price_usd_sigma: NonNegative
    cost_ratio_min: Share
    cost_ratio_max: Share
    yearly_price_change_mean: float
    yearly_price_change_std: NonNegative


class CustomerBase(Strict):
    purchase_probability_min: Share
    purchase_probability_max: Share
    weight_sigma: NonNegative
    cdf_share: Share


class Department(Strict):
    name: str
    staff_share: Share
    head_office_only: bool
    hours_per_unit: NonNegative
    fixed_hours_per_day: NonNegative
    monthly_salary_usd: Positive
    skills: Annotated[list[str], Field(min_length=1)]


class Workforce(Strict):
    departments: Annotated[list[Department], Field(min_length=1)]
    hours_per_day: Annotated[float, Field(gt=0, le=12)]
    max_overtime_hours_per_day: NonNegative
    rest_day_sunday_share: Share
    shift_start_hour: Annotated[int, Field(ge=0, le=11)]
    base_absence_rate: Share
    absence_month_factors: dict[int, Positive]
    absence_reasons: dict[str, Share]
    overtime_cost_multiplier: Positive
    salary_sigma: NonNegative
    cdf_salary_share: Share
    monthly_hours: Positive


class Payroll(Strict):
    """Taux simplifiés et paramétrables, à valider par un expert-comptable local."""

    employee_social_rate: Share
    employer_social_rate: Share
    income_tax_rate: Share
    contributions_payment_day: DayOfMonth


class Payments(Strict):
    channels: dict[Channel, Share]
    dso_days_mean: NonNegative
    dso_days_sigma: NonNegative
    immediate_payment_share: Share
    slow_customer_share: Share
    slow_customer_factor: Positive
    bad_debt_rate: Share
    write_off_after_days: AtLeastOne

    @model_validator(mode="after")
    def _channels_sum_to_one(self) -> "Payments":
        if abs(sum(self.channels.values()) - 1) > 1e-6:
            raise ValueError("la somme des parts de canaux de paiement doit valoir 1")
        return self


class LeadTime(Strict):
    mean: Positive
    std: NonNegative


class Inventory(Strict):
    reorder_policy: Literal["s_S"]
    supplier_lead_time_days: LeadTime
    initial_cover_days: Positive
    safety_days: NonNegative
    cycle_days: Positive
    demand_window_days: AtLeastOne
    supplier_payment_terms_days: Annotated[list[Count], Field(min_length=1)]
    count_share_per_month: Share
    count_error_probability: Share


class Finance(Strict):
    opening_cash_usd: NonNegative
    opening_cash_cdf: NonNegative
    cdf_buffer: NonNegative
    sweep_weekday: Weekday
    rent_usd_per_site: NonNegative
    rent_payment_day: DayOfMonth
    energy_usd_per_site: NonNegative
    energy_payment_day: DayOfMonth
    generator_fuel_weekly_usd_per_site: NonNegative
    operating_expense_usd_mean: NonNegative
    operating_expenses_per_department_per_week: NonNegative
    turnover_tax_rate: Share
    tax_payment_day: DayOfMonth


class AnomalyCounts(Strict):
    expense_fraud: Count
    machine_or_system_outage: Count
    abnormal_absenteeism: Count
    stock_error: Count
    supplier_delay: Count
    customer_churn: Count


class AnomalyEffects(Strict):
    margin_days: Count
    expense_fraud_days: tuple[AtLeastOne, AtLeastOne]
    expense_fraud_multiplier: tuple[Positive, Positive]
    expense_fraud_every_days: AtLeastOne
    outage_days: tuple[AtLeastOne, AtLeastOne]
    outage_capacity_factor: tuple[Share, Share]
    absenteeism_days: tuple[AtLeastOne, AtLeastOne]
    absenteeism_rate: tuple[Share, Share]
    stock_error_fraction: tuple[Share, Share]
    supplier_delay_days: tuple[AtLeastOne, AtLeastOne]
    supplier_delay_multiplier: tuple[Positive, Positive]
    churn_top_customer_share: Share


class SupplierDisruption(Strict):
    type: Literal["supplier_disruption"]
    date: date
    days: AtLeastOne
    supplier_index: AtLeastOne
    lead_time_multiplier: Positive


class CustomerLoss(Strict):
    type: Literal["customer_loss"]
    date: date
    customer_rank: AtLeastOne


Scenario = Annotated[SupplierDisruption | CustomerLoss, Field(discriminator="type")]


class SimulationConfig(Strict):
    seed: Count
    tenant_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]
    company_name: str
    profile: str
    start_date: date
    months: Annotated[int, Field(ge=1, le=60)]
    reporting_currency: Literal["USD"]
    timezone: str
    sites: AtLeastOne
    employees: AtLeastOne
    products: AtLeastOne
    customers: AtLeastOne
    suppliers: AtLeastOne
    economy: Economy
    calendar: Calendar
    demand: Demand
    catalog: Catalog
    customer_base: CustomerBase
    workforce: Workforce
    payroll: Payroll
    payments: Payments
    inventory: Inventory
    finance: Finance
    anomalies: AnomalyCounts
    anomaly_effects: AnomalyEffects
    scenarios: list[Scenario]

    @model_validator(mode="after")
    def _coherence(self) -> "SimulationConfig":
        if self.start_date.day != 1:
            raise ValueError("start_date doit être le premier jour d'un mois")
        if abs(sum(d.staff_share for d in self.workforce.departments) - 1) > 1e-6:
            raise ValueError("la somme des staff_share des services doit valoir 1")
        if self.customers < self.sites:
            raise ValueError("il faut au moins un client par site")
        if self.anomalies.customer_churn > self.customers:
            raise ValueError("plus de clients perdus que de clients")
        return self


def load_config(path: str | Path) -> SimulationConfig:
    with open(path, encoding="utf-8") as handle:
        return SimulationConfig.model_validate(yaml.safe_load(handle))
