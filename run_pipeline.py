"""
End-to-End Runner: SaaS Customer Churn Survival, Cohort Retention & LTV Prediction Suite.

Run with:
    .venv\\Scripts\\python.exe run_pipeline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly without manually setting PYTHONPATH
ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from saas_analytics.data_generator import generate_saas_datasets
from saas_analytics.part_a_wrangling import SaaSDataPipeline
from saas_analytics.part_b_modeling import run_part_b
from saas_analytics.part_c_numpy import run_part_c
from saas_analytics.part_d_storage_viz import run_part_d
from saas_analytics.part_e_pyspark_dl import run_part_e


def main() -> None:
    print("=" * 72)
    print("SaaS Customer Churn Survival, Cohort Retention & LTV Prediction Suite")
    print("=" * 72)

    # Step 0: Generate synthetic relational SaaS tables
    print("\n[0/5] Generating synthetic B2B SaaS relational datasets...")
    raw_paths = generate_saas_datasets(output_dir=ROOT / "data" / "raw", n_customers=1200, max_months=24, seed=42)
    for tbl, path in raw_paths.items():
        print(f"  - {tbl}: {path}")

    # Part A: OOP & Wrangling
    print("\n[1/5] Running Part A: OOP Loaders, Joins, Reshape & GroupBy Chaining...")
    pipeline = SaaSDataPipeline(raw_dir=ROOT / "data" / "raw", processed_dir=ROOT / "data" / "processed")
    part_a_res = pipeline.run_and_save()
    master_df = part_a_res["master_df"]
    print(f"  - Master customer table shape: {master_df.shape}")
    ov = part_a_res["overall_summary"]
    print(f"  - Overall Churn: {ov['total_customers']} total | {ov['active_customers']} active | {ov['churned_customers']} churned ({ov['overall_churn_pct']}%)")
    print(f"  - Cohort retention matrix shape: {part_a_res['retention_matrix'].shape}")
    print(f"  - Sample Account ARR: {part_a_res['sample_account'].company_name} -> ${part_a_res['sample_account'].annual_run_rate():,.2f}")

    # Part B: Statistical & ML Modeling
    print("\n[2/5] Running Part B: Patsy OLS, ARIMA, Lifelines Survival & Leak-Free Sklearn Pipelines...")
    part_b_res = run_part_b(master_df, part_a_res["monthly_mrr"], models_dir=ROOT / "outputs" / "models")
    print(f"  - OLS R2={part_b_res['ols']['diagnostics']['r2']} | Test R2={part_b_res['ols']['diagnostics']['test_r2']} | DW={part_b_res['ols']['diagnostics']['durbin_watson']}")
    print(f"  - ARIMA(1,1,1) AIC={part_b_res['arima']['diagnostics']['aic']} | Ljung-Box p={part_b_res['arima']['diagnostics']['ljung_box_pvalue']}")
    print(f"  - Lifelines Weibull AFT C-Index={part_b_res['survival']['concordance_index']} | Weibull rho={part_b_res['survival']['weibull_rho']}")
    print(f"  - Churn RF CV AUC={part_b_res['ml']['churn_metrics']['rf_cv_auc_mean']} | Test AUC={part_b_res['ml']['churn_metrics']['rf_test_auc']}")
    print(f"  - LTV GBR Test R2={part_b_res['ml']['ltv_metrics']['test_r2']} | RMSE=${part_b_res['ml']['ltv_metrics']['test_rmse']}")

    # Part C: NumPy Vectorization & Numba Ufuncs
    print("\n[3/5] Running Part C: Strided Zero-Copy Views, Ufuncs & Numba @vectorize/@guvectorize...")
    part_c_res = run_part_c(
        master_df,
        pipeline.tables["usage_events"],
        pipeline.tables["invoices"],
        fitted_scale_inv=part_b_res["survival"]["fitted_scale_inv"],
        weibull_rho=part_b_res["survival"]["weibull_rho"],
    )
    print(f"  - C strides={part_c_res['layout']['c_strides']} vs F strides={part_c_res['layout']['f_strides']}")
    print(f"  - Zero-copy rolling view shares_memory={part_c_res['layout']['shares_memory_zero_copy']}")
    print(f"  - np.add.reduceat max diff vs pandas={part_c_res['ufuncs']['reduceat_max_diff_vs_pandas']:.2e}")
    print(f"  - @guvectorize max diff vs NumPy={part_c_res['ufuncs']['guvectorize_max_diff_vs_numpy']:.2e}")

    # Part D: Structured Arrays, @njit(parallel=True), Memmap/HDF5 & Plots
    print("\n[4/5] Running Part D: Structured Arrays, @njit(parallel=True), Memmap/HDF5 & Plots...")
    part_d_res = run_part_d(master_df, part_a_res["retention_matrix"], part_b_res, part_c_res)
    print(f"  - Monte Carlo Speedup: {part_d_res['mc_benchmark']['speedup_x']}x ({part_d_res['mc_benchmark']['numba_parallel_ms']} ms vs {part_d_res['mc_benchmark']['python_estimated_ms']} ms)")
    print(f"  - HDF5 saved: {part_d_res['storage']['hdf5_path']} (groups: {part_d_res['storage']['hdf5_groups']})")
    print(f"  - Diagnostic plots generated: {len(part_d_res['plots'])} PNGs in outputs/plots/")

    # Part E: Packaged PySpark Wheel & PyTorch Deep Learning
    print("\n[5/5] Running Part E: Packaged PySpark (.whl) Audit + PyTorch Deep Learning...")
    part_e_res = run_part_e(
        raw_dir=ROOT / "data" / "raw",
        plan_output_path=ROOT / "outputs" / "catalyst_plan.txt",
    )
    print(f"  - Catalyst plan saved: {part_e_res['catalyst_plan_path']}")
    print(f"  - PyTorch Churn Test ROC-AUC={part_e_res['dl_metrics']['churn_test_roc_auc']} | LTV Test R2={part_e_res['dl_metrics']['ltv_test_r2']}")

    # Save structured summary JSON
    summary = {
        "part_a": {
            "master_rows": int(len(master_df)),
            "master_cols": int(master_df.shape[1]),
            "overall_summary": part_a_res["overall_summary"],
            "plan_summary": part_a_res["plan_summary"].to_dict(orient="records"),
        },
        "part_b": {
            "ols_diagnostics": part_b_res["ols"]["diagnostics"],
            "arima_diagnostics": part_b_res["arima"]["diagnostics"],
            "survival_diagnostics": {
                "concordance_index": part_b_res["survival"]["concordance_index"],
                "weibull_rho": part_b_res["survival"]["weibull_rho"],
                "km_medians": {
                    k: v["median_months"] for k, v in part_b_res["survival"]["km_curves"].items()
                },
            },
            "churn_metrics": part_b_res["ml"]["churn_metrics"],
            "ltv_metrics": part_b_res["ml"]["ltv_metrics"],
        },
        "part_c": {
            "layout": part_c_res["layout"],
            "reduceat_max_diff": part_c_res["ufuncs"]["reduceat_max_diff_vs_pandas"],
            "guvectorize_max_diff": part_c_res["ufuncs"]["guvectorize_max_diff_vs_numpy"],
        },
        "part_d": part_d_res,
        "part_e": {
            "spark_rdd_audit": part_e_res["spark_rdd_audit"].to_dict(orient="records"),
            "catalyst_plan_path": part_e_res["catalyst_plan_path"],
            "dl_metrics": part_e_res["dl_metrics"],
        },
    }
    summary_path = ROOT / "outputs" / "summary_report.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone! Full summary written to: {summary_path}")


if __name__ == "__main__":
    main()
