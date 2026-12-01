"""Traduit le résultat d'une simulation vers le modèle canonique.

Deux ensembles distincts :
- les tables canoniques, telles qu'un client réel pourrait les fournir ;
- la vérité terrain (anomalies, demande non servie, paramètres cachés du
  simulateur), que le moteur d'apprentissage ne doit jamais lire en entrée.
"""

import pandas as pd
from ea_canonical import SCHEMA_VERSION
from ea_canonical.entities import ENTITIES

from .engine import SimulationResult
from .processes.accounting import ACCOUNTS

SOURCE_SYSTEM = "ea-sim"

JOURNALS = {
    "OUV": "Ouverture",
    "VTE": "Ventes",
    "ACH": "Achats",
    "STK": "Stocks",
    "TRE": "Trésorerie",
    "PAI": "Paie",
    "OD": "Opérations diverses",
}


def _blank_to_null(series: pd.Series) -> pd.Series:
    return series.astype(object).where(series.astype(object) != "", None)


def _warehouse(site_ids: pd.Series) -> pd.Series:
    return site_ids.str.replace("SIT-", "WH-", regex=False)


def _price_list(result: SimulationResult) -> pd.DataFrame:
    """Prix de référence au début de la période, puis prix observés lors des changements."""
    lines = result.tables["sales_lines"]
    usd = lines[lines["currency"] == "USD"].sort_values(["product_id", "date"], kind="stable")
    changed = usd["unit_price_original"] != usd.groupby("product_id")["unit_price_original"].shift()
    prices = usd.loc[changed, ["product_id", "date", "unit_price_original"]]
    prices = prices.drop_duplicates(["product_id", "date"], keep="last")
    return pd.DataFrame(
        {
            "product_id": prices["product_id"],
            "valid_from": prices["date"],
            "amount_original": prices["unit_price_original"],
            "currency": "USD",
            "fx_rate": 1.0,
            "amount_usd": prices["unit_price_original"],
        }
    ).reset_index(drop=True)


def _mapped(result: SimulationResult) -> dict[str, pd.DataFrame]:
    t = result.tables
    company = t["company"]
    company_id = company["company_id"].iloc[0]
    employees = t["employees"]
    start = t["fx_rates"]["date"].iloc[0]
    first_rate = float(t["fx_rates"]["rate"].iloc[0])
    salary_rate = employees["salary_currency"].map({"USD": 1.0, "CDF": first_rate})
    salary = (employees["base_salary_usd"] * salary_rate).round(2)
    movements = t["stock_movements"]
    value = movements["quantity"] * movements["unit_cost_usd"]
    receipts = t["goods_receipts"]

    return {
        "company": company.rename(columns={"profile": "industry"}),
        "site": t["sites"].assign(company_id=company_id),
        "department": t["departments"].assign(company_id=company_id),
        "cost_center": t["departments"].assign(cost_center_id=t["departments"]["department_id"]),
        "fx_rate": t["fx_rates"],
        "account": pd.DataFrame(
            {
                "account_code": list(ACCOUNTS),
                "label": list(ACCOUNTS.values()),
                "account_class": [int(code[0]) for code in ACCOUNTS],
            }
        ),
        "journal": pd.DataFrame({"journal_code": list(JOURNALS), "label": list(JOURNALS.values())}),
        "journal_entry": t["journal_entries"].rename(columns={"journal": "journal_code"}),
        "entry_line": t["entry_lines"],
        "invoice": t["invoices"],
        "write_off": t["write_offs"],
        "cash_position": t["cash_positions"],
        "payment": t["payments"].rename(columns={"cost_center": "cost_center_id"}),
        "customer": t["customers"],
        "price_list": _price_list(result),
        "sales_order": t["sales_orders"],
        "sales_line": t["sales_lines"],
        "employee": employees,
        "contract": pd.DataFrame(
            {
                "contract_id": employees["employee_id"].str.replace("EMP-", "CTR-", regex=False),
                "employee_id": employees["employee_id"],
                "start_date": start,
                "amount_original": salary,
                "currency": employees["salary_currency"],
                "fx_rate": salary_rate,
                "amount_usd": salary / salary_rate,
            }
        ),
        "skill": t["skills"],
        "employee_skill": t["employee_skills"],
        "shift": t["shifts"],
        "timesheet": t["timesheets"],
        "absence": t["absences"],
        "payroll_line": t["payroll_lines"],
        "workload_day": t["workload_daily"],
        "product": t["products"],
        "warehouse": pd.DataFrame(
            {
                "warehouse_id": _warehouse(t["sites"]["site_id"]),
                "site_id": t["sites"]["site_id"],
                "name": "Entrepôt " + t["sites"]["name"],
            }
        ),
        "stock_movement": movements.assign(
            warehouse_id=_warehouse(movements["site_id"]),
            unit_cost_original=movements["unit_cost_usd"],
            amount_original=value,
            currency="USD",
            fx_rate=1.0,
            amount_usd=value,
        ),
        "inventory_count": t["inventory_counts"].assign(
            warehouse_id=_warehouse(t["inventory_counts"]["site_id"])
        ),
        "supplier": t["suppliers"],
        "purchase_order": t["purchase_orders"].assign(
            warehouse_id=_warehouse(t["purchase_orders"]["site_id"])
        ),
        "purchase_line": t["purchase_lines"],
        "goods_receipt": receipts.assign(
            warehouse_id=_warehouse(receipts["site_id"]),
            line_no=receipts.groupby("receipt_id", sort=False).cumcount() + 1,
        ),
    }


def to_canonical(result: SimulationResult) -> dict[str, pd.DataFrame]:
    """Tables canoniques complètes, colonnes transverses comprises."""
    # Heure d'ingestion simulée (fin de période) : la sortie reste reproductible.
    last_day = result.tables["fx_rates"]["date"].iloc[-1]
    ingested_at = pd.Timestamp(last_day + pd.Timedelta(days=1), tz="UTC")
    tables = {}
    for name, frame in _mapped(result).items():
        model = ENTITIES[name]
        frame = frame.reset_index(drop=True).copy()
        frame["tenant_id"] = result.config.tenant_id
        keys = [frame[column].astype(str) for column in model.key]
        record_id = keys[0]
        for part in keys[1:]:
            record_id = record_id + "/" + part
        frame["source_system"] = SOURCE_SYSTEM
        frame["source_record_id"] = record_id
        frame["schema_version"] = SCHEMA_VERSION
        frame["ingested_at"] = ingested_at
        for column, field in model.model_fields.items():
            if column not in frame:
                if field.is_required():
                    raise KeyError(f"{name} : colonne obligatoire absente : {column}")
                frame[column] = None
            elif not field.is_required():
                frame[column] = (
                    _blank_to_null(frame[column]) if _is_text(frame[column]) else (frame[column])
                )
        tables[name] = frame[list(model.model_fields)]
    return tables


def _is_text(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def ground_truth(result: SimulationResult) -> dict[str, pd.DataFrame]:
    """Ce qu'aucune entreprise réelle ne connaîtrait : réservé à l'évaluation."""
    t = result.tables

    def pick(name: str, *columns: str) -> pd.DataFrame:
        return t[name][["tenant_id", *columns]]

    orders = t["purchase_orders"]
    return {
        "ground_truth_anomalies": t["ground_truth_anomalies"],
        "lost_sales": t["lost_sales"],
        "latent_sites": pick("sites", "site_id", "size_weight"),
        "latent_departments": pick(
            "departments", "department_id", "hours_per_unit", "fixed_hours_per_day"
        ),
        "latent_products": pick("products", "product_id", "popularity"),
        "latent_customers": pick(
            "customers", "customer_id", "purchase_weight", "purchase_probability", "is_slow_payer"
        ),
        "latent_suppliers": pick("suppliers", "supplier_id", "lead_time_mean_days"),
        "latent_lead_times": orders[["tenant_id", "purchase_order_id", "lead_time_days"]],
    }
