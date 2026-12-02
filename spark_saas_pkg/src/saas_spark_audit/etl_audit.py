"""
PySpark RDD & DataFrame ETL + Catalyst Execution Plan Audit Module.

Packaged as an installable `.whl` (`saas-spark-audit`) for Unit V / CO4.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


def create_spark_session(app_name: str = "SaaS_Churn_LTV_Audit") -> SparkSession:
    """Create a local PySpark session configured cleanly for Windows/Linux."""
    # Ensure PySpark worker uses the active virtual environment Python
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    return (
        SparkSession.builder.appName(app_name)
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )


def _capture_catalyst_plan(df: DataFrame) -> str:
    """Capture PySpark Catalyst optimizer plans (Parsed, Analyzed, Optimized, Physical)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode="extended")
    return buf.getvalue()


def run_spark_etl_and_audit(
    raw_dir: str | Path = "data/raw",
    plan_output_path: str | Path = "outputs/catalyst_plan.txt",
) -> Dict[str, Any]:
    """
    Execute distributed PySpark ETL & Audit:
    1. Load raw CSVs via PySpark DataFrames.
    2. Run RDD map/filter/reduceByKey audit for MRR at risk by plan & cycle.
    3. Build joined & windowed DataFrame feature table for Deep Learning.
    4. Inspect & save Catalyst execution plan (`df.explain(mode='extended')`).
    """
    raw_path = Path(raw_dir)
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("ERROR")

    try:
        customers_sdf = spark.read.csv(str(raw_path / "customers.csv"), header=True, inferSchema=True)
        subs_sdf = spark.read.csv(str(raw_path / "subscriptions.csv"), header=True, inferSchema=True)
        usage_sdf = spark.read.csv(str(raw_path / "usage_events.csv"), header=True, inferSchema=True)

        # ------------------------------------------------------------------
        # 1. PySpark RDD Audit (map -> filter -> reduceByKey)
        # ------------------------------------------------------------------
        # Each tuple: ((plan_tier, billing_cycle), (1, mrr, churned_mrr))
        sub_rdd = subs_sdf.select("plan_tier", "billing_cycle", "mrr", "churned").rdd

        rdd_audit_rows = (
            sub_rdd.filter(lambda r: r["mrr"] is not None and float(r["mrr"]) > 0.0)
            .map(
                lambda r: (
                    (str(r["plan_tier"]), str(r["billing_cycle"])),
                    (
                        1,
                        float(r["mrr"]),
                        float(r["mrr"]) if int(r["churned"]) == 1 else 0.0,
                        int(r["churned"]),
                    ),
                )
            )
            .reduceByKey(
                lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])
            )
            .map(
                lambda kv: {
                    "plan_tier": kv[0][0],
                    "billing_cycle": kv[0][1],
                    "accounts": kv[1][0],
                    "total_mrr": round(kv[1][1], 2),
                    "churned_mrr": round(kv[1][2], 2),
                    "churned_accounts": kv[1][3],
                    "churn_pct": round(100.0 * kv[1][3] / max(kv[1][0], 1), 2),
                }
            )
            .collect()
        )
        rdd_audit_df = pd.DataFrame(rdd_audit_rows).sort_values(["plan_tier", "billing_cycle"]).reset_index(drop=True)

        # ------------------------------------------------------------------
        # 2. PySpark DataFrame ETL + Window Features + Catalyst Plan
        # ------------------------------------------------------------------
        usage_agg_sdf = usage_sdf.groupBy("customer_id").agg(
            F.avg("api_calls").alias("avg_api_calls"),
            F.avg("active_users").alias("avg_active_users"),
            F.avg("support_tickets").alias("avg_tickets"),
            F.coalesce(F.avg("nps_score"), F.lit(7.0)).alias("avg_nps"),
        )

        plan_window = Window.partitionBy("plan_tier").orderBy(F.desc("mrr"))

        features_sdf = (
            customers_sdf.join(subs_sdf, on="customer_id", how="inner")
            .join(usage_agg_sdf, on="customer_id", how="left")
            .withColumn("is_annual", F.when(F.col("billing_cycle") == "Annual", 1.0).otherwise(0.0))
            .withColumn("seat_utilization", F.col("avg_active_users") / F.greatest(F.col("seats"), F.lit(1)))
            .withColumn("api_per_seat", F.col("avg_api_calls") / F.greatest(F.col("seats"), F.lit(1)))
            .withColumn("mrr_rank_in_plan", F.dense_rank().over(plan_window))
            .select(
                "customer_id",
                "plan_tier",
                "region",
                "company_size",
                "seats",
                "mrr",
                "is_annual",
                "avg_api_calls",
                "avg_active_users",
                "avg_tickets",
                "avg_nps",
                "seat_utilization",
                "api_per_seat",
                "mrr_rank_in_plan",
                "tenure_months",
                "churned",
                "ltv_realized",
            )
            .orderBy("customer_id")
        )

        catalyst_plan = _capture_catalyst_plan(features_sdf)
        plan_path = Path(plan_output_path)
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(catalyst_plan, encoding="utf-8")

        features_pdf = features_sdf.toPandas()

        return {
            "rdd_audit_df": rdd_audit_df,
            "features_df": features_pdf,
            "catalyst_plan_path": str(plan_path),
            "catalyst_plan_preview": "\n".join(catalyst_plan.splitlines()[:35]),
        }
    finally:
        spark.stop()
