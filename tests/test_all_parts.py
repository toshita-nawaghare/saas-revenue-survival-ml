"""Unit and integration tests covering all 5 rubric parts (A through E)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from saas_analytics.part_a_wrangling import (
    BaseDataLoader,
    DataValidationError,
    IngestionError,
    LoaderFactory,
    SaaSAccount,
    SaaSDataPipeline,
    SchemaMismatchError,
)
from saas_analytics.part_b_modeling import run_part_b
from saas_analytics.part_c_numpy import (
    gu_discounted_cum_ltv,
    run_part_c,
    weibull_survival_ufunc,
)
from saas_analytics.part_d_storage_viz import (
    CUSTOMER_RECORD_DTYPE,
    benchmark_mc_kernels,
    build_structured_customer_array,
    persist_memmap_and_hdf5,
    generate_diagnostic_plots,
)
from saas_analytics.part_e_pyspark_dl import run_part_e


def test_part_a_oop_exceptions_and_wrangling(sample_raw_dir: Path, tmp_path: Path) -> None:
    # Verify ABC & Factory
    loader = LoaderFactory.create_loader(sample_raw_dir / "customers.csv", required_columns=["customer_id"])
    assert isinstance(loader, BaseDataLoader)
    df = loader.load_and_validate()
    assert len(df) == 240

    # Verify custom exceptions
    with pytest.raises(IngestionError):
        LoaderFactory.create_loader(sample_raw_dir / "data.parquet")
    with pytest.raises(IngestionError):
        LoaderFactory.create_loader(sample_raw_dir / "missing.csv").load_and_validate()
    with pytest.raises(SchemaMismatchError):
        LoaderFactory.create_loader(sample_raw_dir / "customers.csv", required_columns=["nonexistent_col"]).load_and_validate()

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"customer_id": [1], "mrr": [-10.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(DataValidationError):
        LoaderFactory.create_loader(bad_csv, required_columns=["customer_id", "mrr"]).load_and_validate()

    # Verify pipeline joins, reshape, and domain object
    pipe = SaaSDataPipeline(raw_dir=sample_raw_dir, processed_dir=tmp_path / "processed")
    res = pipe.run_and_save()
    assert len(res["master_df"]) == 240
    ov = res["overall_summary"]
    assert ov["total_customers"] == ov["active_customers"] + ov["churned_customers"] == 240
    assert 0.0 <= ov["overall_churn_pct"] <= 100.0
    assert 0 in res["retention_matrix"].columns
    assert (res["retention_matrix"][0] == 100.0).all()
    assert isinstance(res["sample_account"], SaaSAccount)
    assert res["sample_account"].annual_run_rate() == round(res["sample_account"].mrr * 12.0, 2)


def test_part_b_statistical_and_ml_modeling(sample_raw_dir: Path, tmp_path: Path) -> None:
    pipe = SaaSDataPipeline(raw_dir=sample_raw_dir, processed_dir=tmp_path / "processed")
    part_a = pipe.run_and_save()
    res = run_part_b(part_a["master_df"], part_a["monthly_mrr"], models_dir=tmp_path / "models")

    assert res["ols"]["diagnostics"]["r2"] > 0.3
    assert any("C(plan_tier" in c for c in res["ols"]["design_columns"])
    assert any(":" in c for c in res["ols"]["design_columns"])  # interaction terms present
    assert len(res["arima"]["forecast_mean"]) == 6
    assert 0.5 <= res["ml"]["churn_metrics"]["rf_test_auc"] <= 1.0
    assert res["ml"]["ltv_metrics"]["test_rmse"] > 0.0
    assert 0.5 <= res["survival"]["concordance_index"] <= 1.0
    assert "Enterprise" in res["survival"]["km_curves"]
    assert (tmp_path / "models" / "churn_rf_pipeline.joblib").exists()
    assert (tmp_path / "models" / "weibull_aft_model.joblib").exists()


def test_part_c_numpy_strided_views_and_numba(sample_raw_dir: Path, tmp_path: Path) -> None:
    pipe = SaaSDataPipeline(raw_dir=sample_raw_dir, processed_dir=tmp_path / "processed")
    part_a = pipe.run_and_save()
    res = run_part_c(part_a["master_df"], pipe.tables["usage_events"], pipe.tables["invoices"])

    assert res["layout"]["shares_memory_zero_copy"] is True
    assert res["layout"]["c_strides"] != res["layout"]["f_strides"]
    assert res["ufuncs"]["reduceat_max_diff_vs_pandas"] < 1e-6
    assert res["ufuncs"]["guvectorize_max_diff_vs_numpy"] < 1e-6

    # Direct ufunc checks
    s_val = weibull_survival_ufunc(np.array([0.0, 10.0]), np.array([0.05, 0.05]), 1.0)
    assert np.isclose(s_val[0], 1.0)
    assert 0.0 < s_val[1] < 1.0

    mrr_sample = np.array([[100.0, 100.0, 100.0]])
    surv_sample = np.array([[1.0, 0.9, 0.8]])
    cum = gu_discounted_cum_ltv(mrr_sample, surv_sample, 0.0)
    assert np.allclose(cum[0], [100.0, 190.0, 270.0])


def test_part_d_storage_parallel_and_plots(sample_raw_dir: Path, tmp_path: Path) -> None:
    pipe = SaaSDataPipeline(raw_dir=sample_raw_dir, processed_dir=tmp_path / "processed")
    part_a = pipe.run_and_save()
    part_b = run_part_b(part_a["master_df"], part_a["monthly_mrr"], models_dir=tmp_path / "models")
    part_c = run_part_c(
        part_a["master_df"],
        pipe.tables["usage_events"],
        pipe.tables["invoices"],
        fitted_scale_inv=part_b["survival"]["fitted_scale_inv"],
        weibull_rho=part_b["survival"]["weibull_rho"],
    )

    mc_bench = benchmark_mc_kernels(
        part_a["master_df"],
        n_sims=50,
        max_months=12,
        fitted_monthly_hazard=part_b["survival"]["fitted_monthly_hazard"],
    )
    assert mc_bench["speedup_x"] > 1.0

    structured = build_structured_customer_array(part_a["master_df"], mc_bench["mc_ltv"])
    assert structured.dtype == CUSTOMER_RECORD_DTYPE

    storage_info = persist_memmap_and_hdf5(
        structured,
        part_c["ufuncs"]["survival_matrix"],
        part_c["ufuncs"]["cum_ltv_matrix"],
        part_a["retention_matrix"],
        output_dir=tmp_path / "storage",
    )
    assert Path(storage_info["memmap_path"]).exists()
    with h5py.File(storage_info["hdf5_path"], "r") as hf:
        assert "customers" in hf and "models" in hf and "metrics" in hf

    plots = generate_diagnostic_plots(
        part_a["master_df"],
        part_a["retention_matrix"],
        part_b,
        part_c,
        mc_bench,
        plots_dir=tmp_path / "plots",
    )
    assert len(plots) == 3
    for p in plots.values():
        assert Path(p).exists() and Path(p).stat().st_size > 0


def test_part_e_pyspark_wheel_and_pytorch(sample_raw_dir: Path, tmp_path: Path) -> None:
    res = run_part_e(raw_dir=sample_raw_dir, plan_output_path=tmp_path / "catalyst_plan.txt")
    assert not res["spark_rdd_audit"].empty
    plan_text = Path(res["catalyst_plan_path"]).read_text(encoding="utf-8")
    assert "Parsed Logical Plan" in plan_text
    assert "Physical Plan" in plan_text
    assert res["dl_metrics"]["final_loss"] <= res["dl_metrics"]["initial_loss"] + 0.5
    assert 0.4 <= res["dl_metrics"]["churn_test_roc_auc"] <= 1.0
