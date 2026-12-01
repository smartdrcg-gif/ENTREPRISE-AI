"""Référentiels : sites, services, employés, compétences, produits, clients, fournisseurs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SimulationConfig
from .rng import stream


@dataclass(frozen=True)
class Entities:
    company: pd.DataFrame
    sites: pd.DataFrame
    departments: pd.DataFrame
    employees: pd.DataFrame
    skills: pd.DataFrame
    employee_skills: pd.DataFrame
    products: pd.DataFrame
    customers: pd.DataFrame
    suppliers: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        return dict(vars(self))


def largest_remainder(total: int, shares: np.ndarray) -> np.ndarray:
    """Répartit un entier selon des parts, sans perte ni surplus."""
    raw = total * shares / shares.sum()
    counts = np.floor(raw).astype(int)
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[: total - counts.sum()]] += 1
    return counts


def _ids(prefix: str, count: int) -> list[str]:
    return [f"{prefix}-{i:04d}" for i in range(1, count + 1)]


def build_entities(config: SimulationConfig) -> Entities:
    n_sites = config.sites
    # Le premier site (siège) est le plus grand.
    weights = 1 / np.arange(1, n_sites + 1) ** 0.7
    weights /= weights.sum()
    site_ids = _ids("SIT", n_sites)
    sites = pd.DataFrame(
        {
            "site_id": site_ids,
            "name": [f"Site {i}" for i in range(1, n_sites + 1)],
            "is_head_office": [i == 0 for i in range(n_sites)],
            "size_weight": weights,
        }
    )

    depts = config.workforce.departments
    dept_ids = [f"DEP-{d.name.upper()}" for d in depts]
    departments = pd.DataFrame(
        {
            "department_id": dept_ids,
            "name": [d.name for d in depts],
            "head_office_only": [d.head_office_only for d in depts],
            "hours_per_unit": [d.hours_per_unit for d in depts],
            "fixed_hours_per_day": [d.fixed_hours_per_day for d in depts],
        }
    )

    skills = pd.DataFrame(
        [
            {
                "skill_id": f"SKL-{d.name.upper()}-{i:02d}",
                "name": skill,
                "department_id": dept_id,
            }
            for d, dept_id in zip(depts, dept_ids, strict=True)
            for i, skill in enumerate(d.skills, start=1)
        ]
    )

    employees, employee_skills = _employees(config, site_ids, weights, dept_ids, skills)

    rng = stream(config.seed, "suppliers")
    inv = config.inventory
    suppliers = pd.DataFrame(
        {
            "supplier_id": _ids("SUP", config.suppliers),
            "name": [f"Fournisseur {i}" for i in range(1, config.suppliers + 1)],
            "payment_terms_days": rng.choice(inv.supplier_payment_terms_days, config.suppliers),
            "lead_time_mean_days": inv.supplier_lead_time_days.mean
            * rng.uniform(0.75, 1.25, config.suppliers),
            "currency": "USD",
        }
    )

    rng = stream(config.seed, "products")
    cat = config.catalog
    n = config.products
    price = np.round(cat.price_usd_median * np.exp(cat.price_usd_sigma * rng.standard_normal(n)), 2)
    price = np.maximum(price, 0.5)
    popularity = np.exp(config.demand.product_popularity_sigma * rng.standard_normal(n))
    popularity /= popularity.mean()
    supplier_index = rng.permutation(np.arange(n) % config.suppliers)
    cost_ratio = rng.uniform(cat.cost_ratio_min, cat.cost_ratio_max, n)
    products = pd.DataFrame(
        {
            "product_id": _ids("PRD", n),
            "name": [f"Produit {i}" for i in range(1, n + 1)],
            "category": rng.choice(cat.categories, n),
            "base_price_usd": price,
            "unit_cost_usd": np.round(price * cost_ratio, 2),
            "popularity": popularity,
            "supplier_id": suppliers["supplier_id"].to_numpy()[supplier_index],
        }
    )

    company = pd.DataFrame(
        [
            {
                "company_id": config.tenant_id,
                "name": config.company_name,
                "profile": config.profile,
                "country": "CD",
                "reporting_currency": config.reporting_currency,
                "timezone": config.timezone,
                "synthetic": True,
            }
        ]
    )
    return Entities(
        company=company,
        sites=sites,
        departments=departments,
        employees=employees,
        skills=skills,
        employee_skills=employee_skills,
        products=products,
        customers=_customers(config, site_ids, weights),
        suppliers=suppliers,
    )


def _employees(
    config: SimulationConfig,
    site_ids: list[str],
    site_weights: np.ndarray,
    dept_ids: list[str],
    skills: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = stream(config.seed, "employees")
    work = config.workforce
    shares = np.array([d.staff_share for d in work.departments])
    headcounts = largest_remainder(config.employees, shares)
    rows: list[dict] = []
    for dept, dept_id, headcount in zip(work.departments, dept_ids, headcounts, strict=True):
        weights = site_weights.copy()
        if dept.head_office_only:
            weights[1:] = 0
        for site_id, count in zip(site_ids, largest_remainder(headcount, weights), strict=True):
            for _ in range(count):
                salary = dept.monthly_salary_usd * np.exp(work.salary_sigma * rng.standard_normal())
                sunday = rng.random() < work.rest_day_sunday_share
                rows.append(
                    {
                        "employee_id": f"EMP-{len(rows) + 1:04d}",
                        "site_id": site_id,
                        "department_id": dept_id,
                        "base_salary_usd": round(float(salary), 2),
                        "salary_currency": "CDF" if rng.random() < work.cdf_salary_share else "USD",
                        "rest_weekday": 6 if sunday else int(rng.integers(0, 6)),
                        "hire_date": pd.Timestamp(config.start_date),
                    }
                )

    links: list[dict] = []
    for row in rows:
        options = skills.loc[skills["department_id"] == row["department_id"], "skill_id"].tolist()
        count = int(rng.integers(1, len(options) + 1))
        for index in sorted(rng.choice(len(options), count, replace=False).tolist()):
            links.append(
                {
                    "employee_id": row["employee_id"],
                    "skill_id": options[index],
                    "level": int(rng.integers(1, 6)),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(links)


def _customers(
    config: SimulationConfig, site_ids: list[str], site_weights: np.ndarray
) -> pd.DataFrame:
    rng = stream(config.seed, "customers")
    base = config.customer_base
    pay = config.payments
    n = config.customers
    counts = largest_remainder(n - len(site_ids), site_weights) + 1
    site = rng.permutation(np.repeat(site_ids, counts))
    channels = list(pay.channels)
    return pd.DataFrame(
        {
            "customer_id": _ids("CUS", n),
            "name": [f"Client {i}" for i in range(1, n + 1)],
            "site_id": site,
            "purchase_weight": np.exp(base.weight_sigma * rng.standard_normal(n)),
            "purchase_probability": rng.uniform(
                base.purchase_probability_min, base.purchase_probability_max, n
            ),
            "currency": np.where(rng.random(n) < base.cdf_share, "CDF", "USD"),
            "payment_channel": rng.choice(channels, n, p=[pay.channels[c] for c in channels]),
            "is_slow_payer": rng.random(n) < pay.slow_customer_share,
        }
    )
