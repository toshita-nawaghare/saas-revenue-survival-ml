"""
Part A: OOP Architecture & Relational Data Wrangling (Unit I / CO1 - 6 Marks).

Implements:
1. Custom Exception hierarchy (`SaaSAnalyticsError`, `IngestionError`,
   `SchemaMismatchError`, `DataValidationError`).
2. Abstract Base Class (`BaseDataLoader`) + concrete `CSVDataLoader` and
   `JSONDataLoader` + `LoaderFactory`.
3. Domain model (`SaaSAccount`) and `SaaSDataPipeline` with:
   - File I/O with safe error handling
   - Multi-table relational joins (`customers`, `subscriptions`, `usage`, `invoices`)
   - Reshaping (`pivot`, `melt`, `unstack`) for Cohort Retention & Monthly MRR
   - Pandas GroupBy method chaining (`.pipe`, `.assign`, `.groupby`, `.agg`)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Custom Exception Hierarchy
# ---------------------------------------------------------------------------
class SaaSAnalyticsError(Exception):
    """Base exception for all SaaS analytics pipeline errors."""


class IngestionError(SaaSAnalyticsError):
    """Raised when a file is missing, unreadable, or has an unsupported format."""


class SchemaMismatchError(SaaSAnalyticsError):
    """Raised when required columns are missing from a loaded dataset."""


class DataValidationError(SaaSAnalyticsError):
    """Raised when loaded records fail domain sanity checks (e.g., negative MRR)."""


# ---------------------------------------------------------------------------
# 2. Domain Model & Loader Class Hierarchy (ABC + Factory)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SaaSAccount:
    """Lightweight domain representation of a B2B SaaS customer account."""

    customer_id: int
    company_name: str
    plan_tier: str
    mrr: float
    tenure_months: int
    churned: bool

    def annual_run_rate(self) -> float:
        """Return Annualized Recurring Revenue (ARR = MRR * 12)."""
        return round(self.mrr * 12.0, 2)


class BaseDataLoader(ABC):
    """Abstract Base Class defining the contract for all dataset loaders."""

    def __init__(self, path: str | Path, required_columns: Optional[Iterable[str]] = None) -> None:
        self.path = Path(path)
        self.required_columns = list(required_columns or [])

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Read raw data from disk into a pandas DataFrame."""

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate schema and basic data invariants on the loaded DataFrame."""

    def load_and_validate(self) -> pd.DataFrame:
        """Template method combining safe loading and validation."""
        if not self.path.exists():
            raise IngestionError(f"Data file not found: {self.path}")
        df = self.load()
        if df.empty:
            raise DataValidationError(f"Dataset is empty: {self.path}")
        missing = [col for col in self.required_columns if col not in df.columns]
        if missing:
            raise SchemaMismatchError(
                f"Missing columns in {self.path.name}: {missing}"
            )
        return self.validate(df)


class CSVDataLoader(BaseDataLoader):
    """Concrete loader for CSV files."""

    def load(self) -> pd.DataFrame:
        try:
            return pd.read_csv(self.path)
        except Exception as exc:
            raise IngestionError(f"Failed to read CSV {self.path}: {exc}") from exc

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        if "customer_id" in df.columns and df["customer_id"].isna().any():
            raise DataValidationError(f"Null customer_id found in {self.path.name}")
        if "mrr" in df.columns and (df["mrr"] < 0).any():
            raise DataValidationError(f"Negative MRR found in {self.path.name}")
        return df


class JSONDataLoader(BaseDataLoader):
    """Concrete loader for JSON / NDJSON files."""

    def load(self) -> pd.DataFrame:
        try:
            return pd.read_json(self.path)
        except Exception as exc:
            raise IngestionError(f"Failed to read JSON {self.path}: {exc}") from exc

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        if "customer_id" in df.columns and df["customer_id"].isna().any():
            raise DataValidationError(f"Null customer_id found in {self.path.name}")
        return df


class LoaderFactory:
    """Factory that instantiates the proper BaseDataLoader based on file extension."""

    _REGISTRY = {
        ".csv": CSVDataLoader,
        ".json": JSONDataLoader,
    }

    @classmethod
    def create_loader(
        cls,
        path: str | Path,
        required_columns: Optional[Iterable[str]] = None,
    ) -> BaseDataLoader:
        file_path = Path(path)
        ext = file_path.suffix.lower()
        loader_cls = cls._REGISTRY.get(ext)
        if loader_cls is None:
            supported = ", ".join(sorted(cls._REGISTRY))
            raise IngestionError(
                f"Unsupported file extension '{ext}' for {file_path.name}. Supported: {supported}"
            )
        return loader_cls(file_path, required_columns=required_columns)


# ---------------------------------------------------------------------------
# 3. SaaS Relational Wrangling Pipeline (Joins, Reshape, Method Chaining)
# ---------------------------------------------------------------------------
def _add_derived_customer_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Helper used inside `.pipe()` to compute beginner-friendly SaaS KPIs."""
    return df.assign(
        arr=lambda d: (d["mrr"] * 12.0).round(2),
        api_calls_per_seat=lambda d: (d["avg_api_calls"] / d["seats"].clip(lower=1)).round(2),
        seat_utilization=lambda d: (d["avg_active_users"] / d["seats"].clip(lower=1)).clip(0, 1).round(4),
        failed_payment_rate=lambda d: (d["failed_invoices"] / d["total_invoices"].clip(lower=1)).round(4),
        is_annual=lambda d: (d["billing_cycle"] == "Annual").astype(int),
    )


class SaaSDataPipeline:
    """Orchestrates loading, joining, reshaping, and summarizing SaaS tables."""

    REQUIRED_SCHEMAS = {
        "customers": ["customer_id", "industry", "region", "cohort_month", "company_size"],
        "subscriptions": ["subscription_id", "customer_id", "plan_tier", "seats", "mrr", "tenure_months", "churned", "ltv_realized"],
        "usage_events": ["customer_id", "month_index", "activity_month", "api_calls", "active_users", "support_tickets"],
        "invoices": ["invoice_id", "customer_id", "billing_month", "amount_usd", "payment_status"],
    }

    def __init__(self, raw_dir: str | Path = "data/raw", processed_dir: str | Path = "data/processed") -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.tables: Dict[str, pd.DataFrame] = {}

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Load and validate all 4 relational tables via LoaderFactory."""
        for name, req_cols in self.REQUIRED_SCHEMAS.items():
            loader = LoaderFactory.create_loader(self.raw_dir / f"{name}.csv", required_columns=req_cols)
            self.tables[name] = loader.load_and_validate()
        return self.tables

    def build_master_customer_table(self) -> pd.DataFrame:
        """
        Combine all 4 tables into one analytics-ready customer DataFrame using
        GroupBy method chaining + relational left joins.
        """
        if not self.tables:
            self.load_all()

        customers = self.tables["customers"]
        subs = self.tables["subscriptions"]
        usage = self.tables["usage_events"]
        invoices = self.tables["invoices"]

        # GroupBy method chaining on monthly usage events
        usage_agg = (
            usage.sort_values(["customer_id", "month_index"])
            .groupby("customer_id", as_index=False)
            .agg(
                avg_api_calls=("api_calls", "mean"),
                last_api_calls=("api_calls", "last"),
                avg_active_users=("active_users", "mean"),
                total_tickets=("support_tickets", "sum"),
                avg_tickets=("support_tickets", "mean"),
                avg_nps=("nps_score", "mean"),
                observed_months=("month_index", "count"),
            )
            .assign(
                usage_trend_ratio=lambda d: (
                    d["last_api_calls"] / d["avg_api_calls"].clip(lower=1.0)
                ).round(4)
            )
        )

        # GroupBy method chaining on invoices
        invoice_agg = (
            invoices.assign(
                is_failed=lambda d: (d["payment_status"] == "Failed").astype(int),
                is_late=lambda d: (d["payment_status"] == "Late").astype(int),
                paid_amount=lambda d: np.where(d["payment_status"] != "Failed", d["amount_usd"], 0.0),
            )
            .groupby("customer_id", as_index=False)
            .agg(
                total_invoices=("invoice_id", "count"),
                failed_invoices=("is_failed", "sum"),
                late_invoices=("is_late", "sum"),
                total_paid_usd=("paid_amount", "sum"),
            )
        )

        # Relational joins + pipe enrichment
        master = (
            customers.merge(subs, on="customer_id", how="inner", validate="one_to_one")
            .merge(usage_agg, on="customer_id", how="left", validate="one_to_one")
            .merge(invoice_agg, on="customer_id", how="left", validate="one_to_one")
            .pipe(_add_derived_customer_kpis)
            .sort_values("customer_id")
            .reset_index(drop=True)
        )
        return master

    def build_cohort_retention_matrix(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Reshape usage logs into:
        1. Wide Cohort Retention Matrix (`pivot` / `unstack`) showing % active by tenure month.
        2. Long Tidy Cohort Retention DataFrame (`melt`) ready for Seaborn/reporting.
        """
        if not self.tables:
            self.load_all()

        customers = self.tables["customers"][["customer_id", "cohort_month"]]
        usage = self.tables["usage_events"][["customer_id", "month_index"]]

        cohort_counts = (
            usage.merge(customers, on="customer_id", how="inner")
            .groupby(["cohort_month", "month_index"])["customer_id"]
            .nunique()
            .reset_index(name="active_customers")
        )

        # Pivot to wide matrix (rows=cohort_month, cols=month_index)
        cohort_wide_counts = cohort_counts.pivot(
            index="cohort_month", columns="month_index", values="active_customers"
        )
        cohort_sizes = cohort_wide_counts[0]
        retention_matrix = cohort_wide_counts.divide(cohort_sizes, axis=0).mul(100.0).round(2)

        # Melt back to tidy long format
        retention_long = (
            retention_matrix.reset_index()
            .melt(id_vars="cohort_month", var_name="month_index", value_name="retention_pct")
            .dropna(subset=["retention_pct"])
            .assign(month_index=lambda d: d["month_index"].astype(int))
            .sort_values(["cohort_month", "month_index"])
            .reset_index(drop=True)
        )
        return retention_matrix, retention_long

    def compute_monthly_mrr_series(self) -> pd.DataFrame:
        """Aggregate monthly total MRR and churn counts using method chaining."""
        if not self.tables:
            self.load_all()

        invoices = self.tables["invoices"]
        monthly = (
            invoices.loc[invoices["payment_status"] != "Failed"]
            .groupby("billing_month", as_index=False)
            .agg(
                total_mrr=("amount_usd", "sum"),
                active_accounts=("customer_id", "nunique"),
                avg_arpu=("amount_usd", "mean"),
            )
            .assign(billing_date=lambda d: pd.to_datetime(d["billing_month"] + "-01"))
            .sort_values("billing_date")
            .reset_index(drop=True)
        )
        return monthly

    def compute_overall_churn_summary(self, master_df: pd.DataFrame) -> Dict[str, Any]:
        """Compute top-level SaaS KPIs: total, active, churned counts and overall churn %."""
        total = int(len(master_df))
        churned = int(master_df["churned"].sum())
        active = total - churned
        churn_pct = round(100.0 * churned / max(total, 1), 2)
        return {
            "total_customers": total,
            "active_customers": active,
            "churned_customers": churned,
            "overall_churn_pct": churn_pct,
            "total_mrr": round(float(master_df["mrr"].sum()), 2),
            "active_mrr": round(float(master_df.loc[master_df["churned"] == 0, "mrr"].sum()), 2),
            "avg_mrr": round(float(master_df["mrr"].mean()), 2),
            "avg_ltv": round(float(master_df["ltv_realized"].mean()), 2),
        }

    def compute_plan_summary(self, master_df: pd.DataFrame) -> pd.DataFrame:
        """GroupBy method chaining summarizing retention, MRR, and LTV by plan tier."""
        return (
            master_df.groupby(["plan_tier", "billing_cycle"], as_index=False)
            .agg(
                customers=("customer_id", "count"),
                avg_mrr=("mrr", "mean"),
                churn_rate=("churned", "mean"),
                avg_tenure=("tenure_months", "mean"),
                avg_ltv=("ltv_realized", "mean"),
            )
            .assign(
                churn_pct=lambda d: (d["churn_rate"] * 100.0).round(2),
                avg_mrr=lambda d: d["avg_mrr"].round(2),
                avg_tenure=lambda d: d["avg_tenure"].round(2),
                avg_ltv=lambda d: d["avg_ltv"].round(2),
            )
            .sort_values(["plan_tier", "billing_cycle"])
            .reset_index(drop=True)
        )

    def run_and_save(self) -> Dict[str, object]:
        """Execute Part A end-to-end and persist processed artifacts."""
        self.load_all()
        master_df = self.build_master_customer_table()
        retention_matrix, retention_long = self.build_cohort_retention_matrix()
        monthly_mrr = self.compute_monthly_mrr_series()
        overall_summary = self.compute_overall_churn_summary(master_df)
        plan_summary = self.compute_plan_summary(master_df)

        master_path = self.processed_dir / "master_customers.csv"
        cohort_path = self.processed_dir / "cohort_retention_matrix.csv"
        mrr_path = self.processed_dir / "monthly_mrr.csv"

        master_df.to_csv(master_path, index=False)
        retention_matrix.to_csv(cohort_path)
        monthly_mrr.to_csv(mrr_path, index=False)

        sample_account = SaaSAccount(
            customer_id=int(master_df.iloc[0]["customer_id"]),
            company_name=str(master_df.iloc[0]["company_name"]),
            plan_tier=str(master_df.iloc[0]["plan_tier"]),
            mrr=float(master_df.iloc[0]["mrr"]),
            tenure_months=int(master_df.iloc[0]["tenure_months"]),
            churned=bool(master_df.iloc[0]["churned"]),
        )

        return {
            "master_df": master_df,
            "retention_matrix": retention_matrix,
            "retention_long": retention_long,
            "monthly_mrr": monthly_mrr,
            "overall_summary": overall_summary,
            "plan_summary": plan_summary,
            "sample_account": sample_account,
            "paths": {
                "master": str(master_path),
                "cohort": str(cohort_path),
                "monthly_mrr": str(mrr_path),
            },
        }
