"""Entités canoniques (SPEC section 3.1), indépendantes de tout ERP.

Les noms de tables et de colonnes sont en anglais. `sales_line`, `write_off` et
`workload_day` suivent les mêmes règles que les entités citées par la SPEC.
"""

from typing import Annotated, Literal

from pydantic import Field

from .base import (
    TOLERANCE,
    CanonicalRecord,
    CurrencyCode,
    Day,
    Hours,
    Identifier,
    MoneyRecord,
    NonNegative,
    Positive,
    Quantity,
    Rule,
    Timestamp,
    ordered_period,
)

PaymentChannel = Literal["cash", "bank", "mpesa", "orange_money", "airtel_money", "cheque"]
# Plan SYSCOHADA révisé : le premier chiffre est la classe (1 à 9).
AccountCode = Annotated[str, Field(pattern=r"^[1-9]\d*$")]
LineNumber = Annotated[int, Field(ge=1)]

_COMPANY = ("company", "company_id")
_SITE = ("site", "site_id")
_DEPARTMENT = ("department", "department_id")
_COST_CENTER = ("cost_center", "cost_center_id")
_ACCOUNT = ("account", "account_code")
_CUSTOMER = ("customer", "customer_id")
_PRODUCT = ("product", "product_id")
_WAREHOUSE = ("warehouse", "warehouse_id")
_SUPPLIER = ("supplier", "supplier_id")
_EMPLOYEE = ("employee", "employee_id")
_SKILL = ("skill", "skill_id")

_non_negative_amount = Rule(
    "amount_original >= 0", ("amount_original",), lambda r: r.amount_original >= 0
)


# --- Organisation ---------------------------------------------------------------


class Company(CanonicalRecord):
    table = "company"
    key = ("company_id",)
    company_id: Identifier
    name: Identifier
    country: Annotated[str, Field(pattern=r"^[A-Z]{2}$")]
    reporting_currency: CurrencyCode
    timezone: Identifier
    industry: str | None = None


class Site(CanonicalRecord):
    table = "site"
    key = ("site_id",)
    references = {"company_id": _COMPANY}
    site_id: Identifier
    company_id: Identifier
    name: Identifier
    is_head_office: bool


class Department(CanonicalRecord):
    table = "department"
    key = ("department_id",)
    references = {"company_id": _COMPANY}
    department_id: Identifier
    company_id: Identifier
    name: Identifier


class CostCenter(CanonicalRecord):
    table = "cost_center"
    key = ("cost_center_id",)
    references = {"department_id": _DEPARTMENT}
    cost_center_id: Identifier
    name: Identifier
    department_id: str | None = None


# --- Finance et comptabilité ----------------------------------------------------


class FxRate(CanonicalRecord):
    table = "fx_rate"
    key = ("date", "base_currency", "quote_currency")
    date: Day
    base_currency: CurrencyCode
    quote_currency: CurrencyCode
    rate: Positive


class Account(CanonicalRecord):
    table = "account"
    key = ("account_code",)
    account_code: AccountCode
    label: Identifier
    account_class: Annotated[int, Field(ge=1, le=9)]

    rules = (
        Rule(
            "account_class = premier chiffre du code",
            ("account_code", "account_class"),
            lambda r: (
                r.account_code[0] == str(r.account_class)
                if isinstance(r.account_code, str)
                else r.account_code.str[0] == r.account_class.astype(str)
            ),
        ),
    )


class Journal(CanonicalRecord):
    table = "journal"
    key = ("journal_code",)
    journal_code: Identifier
    label: Identifier


class JournalEntry(CanonicalRecord):
    table = "journal_entry"
    key = ("entry_id",)
    references = {"journal_code": ("journal", "journal_code")}
    entry_id: Identifier
    journal_code: Identifier
    date: Day
    label: str
    reference: str | None = None


class EntryLine(MoneyRecord):
    table = "entry_line"
    key = ("entry_id", "line_no")
    references = {"entry_id": ("journal_entry", "entry_id"), "account_code": _ACCOUNT}
    entry_id: Identifier
    line_no: LineNumber
    date: Day
    account_code: AccountCode
    debit_usd: NonNegative
    credit_usd: NonNegative

    rules = (
        Rule(
            "une ligne est au débit ou au crédit",
            ("debit_usd", "credit_usd"),
            lambda r: (r.debit_usd == 0) | (r.credit_usd == 0),
        ),
    )


class Invoice(MoneyRecord):
    table = "invoice"
    key = ("invoice_id",)
    references = {"customer_id": _CUSTOMER, "order_id": ("sales_order", "order_id")}
    rules = (_non_negative_amount,)
    invoice_id: Identifier
    date: Day
    customer_id: Identifier
    order_id: str | None = None
    due_date: Day | None = None


class WriteOff(MoneyRecord):
    table = "write_off"
    key = ("invoice_id",)
    references = {"invoice_id": ("invoice", "invoice_id"), "customer_id": _CUSTOMER}
    rules = (_non_negative_amount,)
    invoice_id: Identifier
    date: Day
    customer_id: Identifier


class Transaction(MoneyRecord):
    table = "transaction"
    key = ("transaction_id",)
    references = {"account_code": _ACCOUNT, "cost_center_id": _COST_CENTER}
    transaction_id: Identifier
    date: Day
    account_code: AccountCode
    cost_center_id: str | None = None
    label: str | None = None


class Budget(MoneyRecord):
    table = "budget"
    key = ("budget_id",)
    references = {"account_code": _ACCOUNT, "cost_center_id": _COST_CENTER}
    rules = (ordered_period("period_start", "period_end"),)
    budget_id: Identifier
    period_start: Day
    period_end: Day
    account_code: str | None = None
    cost_center_id: str | None = None


class CashPosition(MoneyRecord):
    """Position de fin de journée : amount_original est le solde de clôture."""

    table = "cash_position"
    key = ("date", "currency")
    date: Day
    opening_amount_original: float
    inflows_amount_original: NonNegative
    outflows_amount_original: NonNegative
    inflows_usd: NonNegative
    outflows_usd: NonNegative
    fx_revaluation_usd: float

    rules = (
        Rule(
            "clôture = ouverture + encaissements - décaissements",
            ("amount_original", "opening_amount_original"),
            lambda r: (
                abs(
                    r.amount_original
                    - r.opening_amount_original
                    - r.inflows_amount_original
                    + r.outflows_amount_original
                )
                <= TOLERANCE
            ),
        ),
    )


class Payment(MoneyRecord):
    table = "payment"
    key = ("payment_id",)
    references = {"cost_center_id": _COST_CENTER}
    rules = (_non_negative_amount,)
    payment_id: Identifier
    date: Day
    direction: Literal["in", "out"]
    category: Identifier
    channel: PaymentChannel
    reference_id: str | None = None
    counterparty_id: str | None = None
    cost_center_id: str | None = None


# --- Commercial -----------------------------------------------------------------


class Customer(CanonicalRecord):
    table = "customer"
    key = ("customer_id",)
    references = {"site_id": _SITE}
    customer_id: Identifier
    name: Identifier
    currency: CurrencyCode
    site_id: str | None = None
    payment_channel: PaymentChannel | None = None


class PriceList(MoneyRecord):
    table = "price_list"
    key = ("product_id", "valid_from", "currency")
    references = {"product_id": _PRODUCT}
    rules = (_non_negative_amount,)
    product_id: Identifier
    valid_from: Day


class SalesOrder(MoneyRecord):
    table = "sales_order"
    key = ("order_id",)
    references = {"site_id": _SITE, "customer_id": _CUSTOMER}
    rules = (_non_negative_amount,)
    order_id: Identifier
    date: Day
    site_id: Identifier
    customer_id: Identifier


class SalesLine(MoneyRecord):
    table = "sales_line"
    key = ("order_id", "line_no")
    references = {
        "order_id": ("sales_order", "order_id"),
        "site_id": _SITE,
        "product_id": _PRODUCT,
    }
    rules = (_non_negative_amount,)
    order_id: Identifier
    line_no: LineNumber
    date: Day
    site_id: Identifier
    product_id: Identifier
    quantity: Annotated[int, Field(gt=0)]
    unit_price_original: NonNegative


# --- Ressources humaines et temps -----------------------------------------------


class Employee(CanonicalRecord):
    """Aucune donnée nominative : l'identifiant est un pseudonyme."""

    table = "employee"
    key = ("employee_id",)
    references = {"site_id": _SITE, "department_id": _DEPARTMENT}
    employee_id: Identifier
    site_id: Identifier
    department_id: Identifier
    hire_date: Day
    end_date: Day | None = None


class Contract(MoneyRecord):
    """amount_original : salaire de base mensuel."""

    table = "contract"
    key = ("contract_id",)
    references = {"employee_id": _EMPLOYEE}
    rules = (_non_negative_amount, ordered_period("start_date", "end_date"))
    contract_id: Identifier
    employee_id: Identifier
    start_date: Day
    end_date: Day | None = None


class Skill(CanonicalRecord):
    table = "skill"
    key = ("skill_id",)
    references = {"department_id": _DEPARTMENT}
    skill_id: Identifier
    name: Identifier
    department_id: str | None = None


class EmployeeSkill(CanonicalRecord):
    table = "employee_skill"
    key = ("employee_id", "skill_id")
    references = {"employee_id": _EMPLOYEE, "skill_id": _SKILL}
    employee_id: Identifier
    skill_id: Identifier
    level: Annotated[int, Field(ge=1, le=5)]


class Shift(CanonicalRecord):
    table = "shift"
    key = ("employee_id", "planned_start_at")
    references = {"employee_id": _EMPLOYEE, "site_id": _SITE, "department_id": _DEPARTMENT}
    rules = (ordered_period("planned_start_at", "planned_end_at"),)
    employee_id: Identifier
    date: Day
    site_id: Identifier
    department_id: Identifier
    planned_start_at: Timestamp
    planned_end_at: Timestamp


class Task(CanonicalRecord):
    table = "task"
    key = ("task_id",)
    references = {"employee_id": _EMPLOYEE, "skill_id": _SKILL}
    task_id: Identifier
    date: Day
    estimated_hours: Hours
    actual_hours: Hours | None = None
    employee_id: str | None = None
    skill_id: str | None = None


class Timesheet(CanonicalRecord):
    table = "timesheet"
    key = ("employee_id", "start_at")
    references = {
        "employee_id": _EMPLOYEE,
        "site_id": _SITE,
        "department_id": _DEPARTMENT,
        "task_id": ("task", "task_id"),
    }
    rules = (ordered_period("start_at", "end_at"),)
    employee_id: Identifier
    date: Day
    site_id: Identifier
    department_id: Identifier
    start_at: Timestamp
    end_at: Timestamp
    regular_hours: Hours
    overtime_hours: Hours
    task_id: str | None = None


class Absence(CanonicalRecord):
    table = "absence"
    key = ("employee_id", "date")
    references = {"employee_id": _EMPLOYEE}
    employee_id: Identifier
    date: Day
    reason: Identifier


class PayrollLine(MoneyRecord):
    """Les cotisations et retenues sont des lignes typées ; aucun taux n'est codé ici."""

    table = "payroll_line"
    key = ("period", "employee_id", "line_type")
    references = {"employee_id": _EMPLOYEE, "department_id": _DEPARTMENT}
    rules = (_non_negative_amount,)
    period: Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
    date: Day
    employee_id: Identifier
    department_id: Identifier
    line_type: Identifier
    kind: Literal["earning", "deduction", "employer_charge"]
    hours: Hours


class WorkloadDay(CanonicalRecord):
    """Charge de travail d'un service sur un site pour un jour."""

    table = "workload_day"
    key = ("date", "site_id", "department_id")
    references = {"site_id": _SITE, "department_id": _DEPARTMENT}
    date: Day
    site_id: Identifier
    department_id: Identifier
    new_hours: Hours
    backlog_in_hours: Hours
    hours_needed: Hours
    scheduled_employees: Quantity
    present_employees: Quantity
    capacity_hours: Hours
    overtime_hours: Hours
    processed_hours: Hours
    backlog_hours: Hours


# --- Stocks et achats -----------------------------------------------------------


class Product(CanonicalRecord):
    table = "product"
    key = ("product_id",)
    references = {"supplier_id": _SUPPLIER}
    product_id: Identifier
    name: Identifier
    category: str | None = None
    supplier_id: str | None = None


class Warehouse(CanonicalRecord):
    table = "warehouse"
    key = ("warehouse_id",)
    references = {"site_id": _SITE}
    warehouse_id: Identifier
    site_id: Identifier
    name: Identifier


class StockMovement(MoneyRecord):
    """Quantité et valeur signées : positives en entrée, négatives en sortie."""

    table = "stock_movement"
    key = ("movement_id",)
    references = {"warehouse_id": _WAREHOUSE, "product_id": _PRODUCT}
    movement_id: Identifier
    date: Day
    warehouse_id: Identifier
    product_id: Identifier
    movement_type: Literal["initial", "receipt", "sale", "adjustment", "transfer"]
    quantity: int
    unit_cost_original: NonNegative
    reference_id: str | None = None


class InventoryCount(CanonicalRecord):
    table = "inventory_count"
    key = ("count_id",)
    references = {"warehouse_id": _WAREHOUSE, "product_id": _PRODUCT}
    count_id: Identifier
    date: Day
    warehouse_id: Identifier
    product_id: Identifier
    theoretical_quantity: Quantity
    counted_quantity: Quantity
    difference: int

    rules = (
        Rule(
            "difference = compté - théorique",
            ("difference", "counted_quantity", "theoretical_quantity"),
            lambda r: r.difference == r.counted_quantity - r.theoretical_quantity,
        ),
    )


class Supplier(CanonicalRecord):
    table = "supplier"
    key = ("supplier_id",)
    supplier_id: Identifier
    name: Identifier
    currency: CurrencyCode
    payment_terms_days: Quantity | None = None


class PurchaseOrder(MoneyRecord):
    """Seules les informations connues à la commande ; le délai réel se lit aux réceptions."""

    table = "purchase_order"
    key = ("purchase_order_id",)
    references = {"supplier_id": _SUPPLIER, "warehouse_id": _WAREHOUSE}
    rules = (_non_negative_amount, ordered_period("date", "expected_date"))
    purchase_order_id: Identifier
    date: Day
    supplier_id: Identifier
    warehouse_id: Identifier
    expected_date: Day | None = None


class PurchaseLine(MoneyRecord):
    table = "purchase_line"
    key = ("purchase_order_id", "line_no")
    references = {
        "purchase_order_id": ("purchase_order", "purchase_order_id"),
        "product_id": _PRODUCT,
    }
    rules = (_non_negative_amount,)
    purchase_order_id: Identifier
    line_no: LineNumber
    product_id: Identifier
    quantity: Annotated[int, Field(gt=0)]


class GoodsReceipt(MoneyRecord):
    """Une ligne par produit réceptionné."""

    table = "goods_receipt"
    key = ("receipt_id", "line_no")
    references = {
        "purchase_order_id": ("purchase_order", "purchase_order_id"),
        "supplier_id": _SUPPLIER,
        "warehouse_id": _WAREHOUSE,
        "product_id": _PRODUCT,
    }
    rules = (_non_negative_amount,)
    receipt_id: Identifier
    line_no: LineNumber
    date: Day
    supplier_id: Identifier
    warehouse_id: Identifier
    product_id: Identifier
    quantity: Annotated[int, Field(gt=0)]
    purchase_order_id: str | None = None


# --- Production -----------------------------------------------------------------


class Machine(CanonicalRecord):
    table = "machine"
    key = ("machine_id",)
    references = {"site_id": _SITE}
    machine_id: Identifier
    site_id: Identifier
    name: Identifier


class WorkOrder(CanonicalRecord):
    table = "work_order"
    key = ("work_order_id",)
    references = {"site_id": _SITE, "product_id": _PRODUCT}
    rules = (ordered_period("start_date", "end_date"),)
    work_order_id: Identifier
    site_id: Identifier
    product_id: Identifier
    planned_quantity: NonNegative
    start_date: Day
    end_date: Day | None = None
    produced_quantity: NonNegative | None = None


class Operation(CanonicalRecord):
    table = "operation"
    key = ("operation_id",)
    references = {
        "work_order_id": ("work_order", "work_order_id"),
        "machine_id": ("machine", "machine_id"),
    }
    operation_id: Identifier
    work_order_id: Identifier
    sequence: LineNumber
    machine_id: str | None = None
    duration_hours: Hours | None = None


class Downtime(CanonicalRecord):
    table = "downtime"
    key = ("downtime_id",)
    references = {"machine_id": ("machine", "machine_id")}
    rules = (ordered_period("start_at", "end_at"),)
    downtime_id: Identifier
    machine_id: Identifier
    start_at: Timestamp
    end_at: Timestamp | None = None
    reason: str | None = None


class MaterialConsumption(CanonicalRecord):
    table = "material_consumption"
    key = ("consumption_id",)
    references = {"work_order_id": ("work_order", "work_order_id"), "product_id": _PRODUCT}
    consumption_id: Identifier
    work_order_id: Identifier
    product_id: Identifier
    date: Day
    quantity: NonNegative


# --- Projets --------------------------------------------------------------------


class Project(CanonicalRecord):
    table = "project"
    key = ("project_id",)
    references = {"customer_id": _CUSTOMER}
    rules = (ordered_period("start_date", "end_date"),)
    project_id: Identifier
    name: Identifier
    start_date: Day
    end_date: Day | None = None
    customer_id: str | None = None


class Milestone(CanonicalRecord):
    table = "milestone"
    key = ("milestone_id",)
    references = {"project_id": ("project", "project_id")}
    milestone_id: Identifier
    project_id: Identifier
    name: Identifier
    due_date: Day
    achieved_date: Day | None = None


class ProjectTask(CanonicalRecord):
    table = "project_task"
    key = ("project_task_id",)
    references = {"project_id": ("project", "project_id"), "task_id": ("task", "task_id")}
    project_task_id: Identifier
    project_id: Identifier
    task_id: Identifier


# --- Gouvernance ----------------------------------------------------------------


class Kpi(CanonicalRecord):
    table = "kpi"
    key = ("kpi_id", "date")
    kpi_id: Identifier
    name: Identifier
    date: Day
    value: float
    unit: str | None = None


class Objective(CanonicalRecord):
    table = "objective"
    key = ("objective_id",)
    objective_id: Identifier
    label: Identifier
    target_date: Day
    target_value: float | None = None
    kpi_id: str | None = None


class Decision(CanonicalRecord):
    table = "decision"
    key = ("decision_id",)
    decision_id: Identifier
    date: Day
    label: Identifier
    decided_by: str | None = None


class RecommendationFeedback(CanonicalRecord):
    table = "recommendation_feedback"
    key = ("feedback_id",)
    feedback_id: Identifier
    recommendation_id: Identifier
    date: Day
    verdict: Literal["relevant", "false_positive", "applied", "rejected"]
    comment: str | None = None


ENTITIES: dict[str, type[CanonicalRecord]] = {
    model.table: model
    for model in (
        Company, Site, Department, CostCenter,
        FxRate, Account, Journal, JournalEntry, EntryLine, Invoice, WriteOff,
        Transaction, Budget, CashPosition, Payment,
        Customer, PriceList, SalesOrder, SalesLine,
        Employee, Contract, Skill, EmployeeSkill, Shift, Task, Timesheet, Absence,
        PayrollLine, WorkloadDay,
        Product, Warehouse, StockMovement, InventoryCount,
        Supplier, PurchaseOrder, PurchaseLine, GoodsReceipt,
        Machine, WorkOrder, Operation, Downtime, MaterialConsumption,
        Project, Milestone, ProjectTask,
        Kpi, Objective, Decision, RecommendationFeedback,
    )
}  # fmt: skip
