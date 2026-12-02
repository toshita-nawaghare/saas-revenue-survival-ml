"""
Part D: Structured Arrays, Numba Parallel Kernels, Out-of-Core Persistence &
Multi-Panel Diagnostic Plots (Unit IV / CO3 - 6 Marks).

Implements:
1. NumPy structured dtype (`CUSTOMER_RECORD_DTYPE`) for compact typed storage.
2. Numba `@njit(parallel=True)` Monte Carlo SaaS Survival & LTV simulator using
   `prange` + pure-Python benchmark comparison.
3. Out-of-core persistence via `np.memmap` (chunked read) and `h5py` HDF5
   hierarchical storage with gzip compression and attributes.
4. Multi-panel Seaborn/Matplotlib diagnostic figures saved to `outputs/plots/`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numba import njit, prange


PLAN_TO_CODE = {"Starter": 0, "Growth": 1, "Enterprise": 2}

CUSTOMER_RECORD_DTYPE = np.dtype(
    [
        ("customer_id", "i4"),
        ("plan_code", "i1"),
        ("seats", "i4"),
        ("mrr", "f8"),
        ("tenure_months", "i4"),
        ("churned", "u1"),
        ("ltv_realized", "f8"),
        ("predicted_ltv_mc", "f8"),
    ]
)


# ---------------------------------------------------------------------------
# 1. Numba @njit(parallel=True) Monte Carlo SaaS LTV Kernel
# ---------------------------------------------------------------------------
@njit(parallel=True)
def monte_carlo_ltv_njit_parallel(
    mrr_arr: np.ndarray,
    hazard_arr: np.ndarray,
    n_sims: int,
    max_months: int,
    discount_rate: float,
) -> np.ndarray:
    """
    Parallel Monte Carlo LTV simulator across customers (`prange`).
    Uses a fast thread-safe xorshift64* PRNG seeded uniquely per customer
    so parallel execution is 100% race-free and deterministic.
    """
    n_customers = mrr_arr.shape[0]
    out_ltv = np.empty(n_customers, dtype=np.float64)

    for i in prange(n_customers):
        mrr = mrr_arr[i]
        h = hazard_arr[i]
        state = np.uint64(88172645463325252 + i * 1000003)
        total_ltv = 0.0

        for _ in range(n_sims):
            sim_rev = 0.0
            for m in range(max_months):
                # xorshift64* uniform random number in (0, 1)
                state ^= state >> np.uint64(12)
                state ^= state << np.uint64(25)
                state ^= state >> np.uint64(27)
                rnd = ((state * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)

                sim_rev += mrr / ((1.0 + discount_rate) ** m)
                if rnd < h:
                    break
            total_ltv += sim_rev

        out_ltv[i] = total_ltv / n_sims

    return out_ltv


def monte_carlo_ltv_python(
    mrr_arr: np.ndarray,
    hazard_arr: np.ndarray,
    n_sims: int,
    max_months: int,
    discount_rate: float,
) -> np.ndarray:
    """Pure-Python baseline implementation for speedup benchmarking."""
    n_customers = len(mrr_arr)
    out_ltv = np.empty(n_customers, dtype=np.float64)
    rng = np.random.default_rng(123)

    for i in range(n_customers):
        mrr = float(mrr_arr[i])
        h = float(hazard_arr[i])
        total_ltv = 0.0
        for _ in range(n_sims):
            sim_rev = 0.0
            for m in range(max_months):
                sim_rev += mrr / ((1.0 + discount_rate) ** m)
                if rng.random() < h:
                    break
            total_ltv += sim_rev
        out_ltv[i] = total_ltv / n_sims

    return out_ltv


def benchmark_mc_kernels(
    master_df: pd.DataFrame,
    n_sims: int = 200,
    max_months: int = 24,
    fitted_monthly_hazard: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run Monte Carlo LTV with both Pure Python and @njit(parallel=True) and measure speedup."""
    mrr_arr = master_df["mrr"].to_numpy(dtype=np.float64)
    if fitted_monthly_hazard is None:
        plan_rates = master_df.groupby("plan_tier")["churned"].mean().to_dict()
        hazard_arr = np.clip(master_df["plan_tier"].map(plan_rates).to_numpy(dtype=np.float64) / 10.0, 0.005, 0.35)
    else:
        hazard_arr = np.asarray(fitted_monthly_hazard, dtype=np.float64)

    # Warmup JIT compilation on tiny slice
    _ = monte_carlo_ltv_njit_parallel(mrr_arr[:4], hazard_arr[:4], 10, max_months, 0.01)

    t0 = time.perf_counter()
    mc_ltv_numba = monte_carlo_ltv_njit_parallel(mrr_arr, hazard_arr, n_sims, max_months, 0.01)
    numba_ms = (time.perf_counter() - t0) * 1000.0

    # Benchmark pure Python on first 200 customers and scale linearly if needed, or run all if fast
    subset = min(len(mrr_arr), 250)
    t1 = time.perf_counter()
    _ = monte_carlo_ltv_python(mrr_arr[:subset], hazard_arr[:subset], n_sims, max_months, 0.01)
    py_subset_ms = (time.perf_counter() - t1) * 1000.0
    py_estimated_full_ms = py_subset_ms * (len(mrr_arr) / subset)

    speedup = py_estimated_full_ms / max(numba_ms, 1e-6)

    return {
        "mc_ltv": mc_ltv_numba,
        "numba_parallel_ms": round(numba_ms, 2),
        "python_estimated_ms": round(py_estimated_full_ms, 2),
        "speedup_x": round(speedup, 1),
    }


# ---------------------------------------------------------------------------
# 2. Structured Array, np.memmap, and HDF5 Out-of-Core Persistence
# ---------------------------------------------------------------------------
def build_structured_customer_array(master_df: pd.DataFrame, mc_ltv: np.ndarray) -> np.ndarray:
    """Pack customer metrics into a compact NumPy structured array."""
    arr = np.empty(len(master_df), dtype=CUSTOMER_RECORD_DTYPE)
    arr["customer_id"] = master_df["customer_id"].to_numpy(dtype=np.int32)
    arr["plan_code"] = master_df["plan_tier"].map(PLAN_TO_CODE).to_numpy(dtype=np.int8)
    arr["seats"] = master_df["seats"].to_numpy(dtype=np.int32)
    arr["mrr"] = master_df["mrr"].to_numpy(dtype=np.float64)
    arr["tenure_months"] = master_df["tenure_months"].to_numpy(dtype=np.int32)
    arr["churned"] = master_df["churned"].to_numpy(dtype=np.uint8)
    arr["ltv_realized"] = master_df["ltv_realized"].to_numpy(dtype=np.float64)
    arr["predicted_ltv_mc"] = mc_ltv
    return arr


def persist_memmap_and_hdf5(
    structured_arr: np.ndarray,
    survival_matrix: np.ndarray,
    cum_ltv_matrix: np.ndarray,
    retention_matrix: pd.DataFrame,
    output_dir: str | Path = "outputs/storage",
) -> Dict[str, Any]:
    """
    Save matrices to out-of-core `np.memmap` binary files and hierarchical `HDF5`.
    Demonstrates chunked out-of-core reading without loading entire tensors.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # A. np.memmap persistence
    memmap_path = out / "cum_ltv_tensor.dat"
    mm = np.memmap(memmap_path, dtype="float64", mode="w+", shape=cum_ltv_matrix.shape)
    mm[:] = cum_ltv_matrix[:]
    mm.flush()
    del mm  # Close writer handle

    # Read out-of-core in 300-row chunks
    mm_reader = np.memmap(memmap_path, dtype="float64", mode="r", shape=cum_ltv_matrix.shape)
    chunk_size = 300
    chunk_means = []
    for start in range(0, mm_reader.shape[0], chunk_size):
        end = min(start + chunk_size, mm_reader.shape[0])
        chunk_means.append(float(mm_reader[start:end, -1].mean()))
    memmap_overall_mean = float(mm_reader[:, -1].mean())
    del mm_reader

    # B. HDF5 hierarchical persistence
    hdf5_path = out / "saas_analytics.h5"
    with h5py.File(hdf5_path, "w") as hf:
        hf.attrs["project"] = "SaaS Customer Churn Survival & LTV Suite"
        hf.attrs["n_customers"] = int(len(structured_arr))

        g_cust = hf.create_group("customers")
        g_cust.create_dataset("structured_records", data=structured_arr, compression="gzip")

        g_mod = hf.create_group("models")
        g_mod.create_dataset("survival_matrix", data=survival_matrix, compression="gzip")
        g_mod.create_dataset("cum_ltv_matrix", data=cum_ltv_matrix, compression="gzip")

        g_met = hf.create_group("metrics")
        ret_arr = np.nan_to_num(retention_matrix.to_numpy(dtype=np.float64), nan=-1.0)
        ds_ret = g_met.create_dataset("cohort_retention_matrix", data=ret_arr, compression="gzip")
        ds_ret.attrs["cohorts"] = [str(c) for c in retention_matrix.index]

    # Verify HDF5 slice read
    with h5py.File(hdf5_path, "r") as hf:
        sample_records = hf["customers/structured_records"][:3]
        h5_groups = list(hf.keys())

    return {
        "memmap_path": str(memmap_path),
        "memmap_shape": cum_ltv_matrix.shape,
        "memmap_chunk_means": [round(x, 2) for x in chunk_means],
        "memmap_final_ltv_mean": round(memmap_overall_mean, 2),
        "hdf5_path": str(hdf5_path),
        "hdf5_groups": h5_groups,
        "hdf5_sample_ids": sample_records["customer_id"].tolist(),
    }


# ---------------------------------------------------------------------------
# 3. Multi-Panel Seaborn / Matplotlib Diagnostic Plots
# ---------------------------------------------------------------------------
def generate_diagnostic_plots(
    master_df: pd.DataFrame,
    retention_matrix: pd.DataFrame,
    part_b_res: Dict[str, Any],
    part_c_res: Dict[str, Any],
    mc_bench: Dict[str, Any],
    plots_dir: str | Path = "outputs/plots",
) -> Dict[str, str]:
    """Create 3 multi-panel diagnostic figures and save them as PNGs."""
    sns.set_theme(style="whitegrid", palette="deep")
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Cohort Retention, Kaplan-Meier Survival, Churn Breakdown & LTV ---
    fig1, axes1 = plt.subplots(2, 2, figsize=(15, 10.5))

    ret_display = retention_matrix.iloc[:, :12]
    sns.heatmap(
        ret_display,
        annot=False,
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        ax=axes1[0, 0],
        cbar_kws={"label": "Retention (%)"},
    )
    axes1[0, 0].set_title("Cohort Retention Heatmap (First 12 Months)")
    axes1[0, 0].set_xlabel("Tenure Month")
    axes1[0, 0].set_ylabel("Signup Cohort")

    km_curves = part_b_res["survival"]["km_curves"]
    for tier in ["Enterprise", "Growth", "Starter"]:
        c = km_curves[tier]
        t = np.array(c["timeline"])
        s = np.array(c["survival"]) * 100.0
        lo = np.array(c["ci_lower"]) * 100.0
        hi = np.array(c["ci_upper"]) * 100.0
        axes1[0, 1].step(t, s, where="post", linewidth=2.2, label=tier)
        axes1[0, 1].fill_between(t, lo, hi, step="post", alpha=0.16)
    axes1[0, 1].set_title(
        f"Kaplan-Meier Survival Curves by Plan (Weibull AFT C-Index={part_b_res['survival']['concordance_index']})"
    )
    axes1[0, 1].set_xlabel("Tenure (Months)")
    axes1[0, 1].set_ylabel("Survival Probability (%)")
    axes1[0, 1].legend(title="Plan Tier")

    churn_counts = (
        master_df.assign(Status=np.where(master_df["churned"] == 1, "Churned", "Active"))
        .groupby(["plan_tier", "Status"], as_index=False)["customer_id"]
        .count()
        .rename(columns={"customer_id": "Customers"})
    )
    sns.barplot(
        data=churn_counts,
        x="plan_tier",
        y="Customers",
        hue="Status",
        order=["Starter", "Growth", "Enterprise"],
        palette={"Active": "#1b9e77", "Churned": "#d95f02"},
        ax=axes1[1, 0],
    )
    axes1[1, 0].set_title(
        f"Active vs Churned Customers (Overall Churn = {master_df['churned'].mean()*100:.1f}%)"
    )
    axes1[1, 0].set_xlabel("Plan Tier")
    axes1[1, 0].set_ylabel("Customer Count")

    sns.boxplot(
        data=master_df,
        x="plan_tier",
        y="ltv_realized",
        order=["Starter", "Growth", "Enterprise"],
        ax=axes1[1, 1],
    )
    axes1[1, 1].set_title("Realized Customer LTV Distribution")
    axes1[1, 1].set_xlabel("Plan Tier")
    axes1[1, 1].set_ylabel("Realized LTV (USD)")

    fig1.tight_layout()
    fig1_path = out / "01_cohort_retention_and_survival.png"
    fig1.savefig(fig1_path, dpi=150)
    plt.close(fig1)

    # --- Figure 2: OLS & ARIMA Statistical Diagnostics ---
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    ols = part_b_res["ols"]
    arima = part_b_res["arima"]

    axes2[0, 0].scatter(ols["fitted"], ols["residuals"], alpha=0.45, s=18)
    axes2[0, 0].axhline(0.0, color="crimson", linestyle="--", linewidth=1.5)
    axes2[0, 0].set_title("OLS Residuals vs Fitted LTV")
    axes2[0, 0].set_xlabel("Fitted LTV (USD)")
    axes2[0, 0].set_ylabel("Residual (USD)")

    sns.histplot(ols["residuals"], kde=True, bins=30, ax=axes2[0, 1], color="steelblue")
    axes2[0, 1].set_title("OLS Residual Distribution")
    axes2[0, 1].set_xlabel("Residual (USD)")

    axes2[1, 0].scatter(ols["y_test"], ols["test_preds"], alpha=0.5, s=20, color="teal")
    max_val = max(float(ols["y_test"].max()), float(ols["test_preds"].max()))
    axes2[1, 0].plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Ideal y = x")
    axes2[1, 0].set_title(f"OLS Out-of-Sample LTV (Test R2 = {ols['diagnostics']['test_r2']})")
    axes2[1, 0].set_xlabel("Actual LTV (USD)")
    axes2[1, 0].set_ylabel("Predicted LTV (USD)")
    axes2[1, 0].legend()

    hist_s = arima["series"]
    fc_mean = arima["forecast_mean"]
    fc_ci = arima["forecast_ci"]
    axes2[1, 1].plot(hist_s.index, hist_s.values, marker="o", label="Observed MRR")
    axes2[1, 1].plot(fc_mean.index, fc_mean.values, marker="s", linestyle="--", color="darkorange", label="ARIMA(1,1,1) Forecast")
    axes2[1, 1].fill_between(
        fc_ci.index,
        fc_ci.iloc[:, 0].values,
        fc_ci.iloc[:, 1].values,
        color="orange",
        alpha=0.20,
        label="95% CI",
    )
    axes2[1, 1].set_title("Monthly SaaS MRR & 6-Month ARIMA Forecast")
    axes2[1, 1].set_xlabel("Billing Month")
    axes2[1, 1].set_ylabel("Total MRR (USD)")
    axes2[1, 1].tick_params(axis="x", rotation=30)
    axes2[1, 1].legend()

    fig2.tight_layout()
    fig2_path = out / "02_ols_arima_diagnostics.png"
    fig2.savefig(fig2_path, dpi=150)
    plt.close(fig2)

    # --- Figure 3: Leak-Free Churn ML & Numba Parallel Benchmark ---
    fig3, axes3 = plt.subplots(1, 3, figsize=(19, 5.5))
    ml = part_b_res["ml"]

    fpr_lr, tpr_lr = ml["roc_curves"]["lr"]
    fpr_rf, tpr_rf = ml["roc_curves"]["rf"]
    axes3[0].plot(fpr_lr, tpr_lr, label=f"LogReg (AUC={ml['churn_metrics']['lr_test_auc']})", linewidth=2)
    axes3[0].plot(fpr_rf, tpr_rf, label=f"RandomForest (AUC={ml['churn_metrics']['rf_test_auc']})", linewidth=2)
    axes3[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes3[0].set_title("Leak-Free Churn Prediction ROC Curves")
    axes3[0].set_xlabel("False Positive Rate")
    axes3[0].set_ylabel("True Positive Rate")
    axes3[0].legend()

    imp_df = ml["feature_importance"].head(10).sort_values("importance", ascending=True)
    axes3[1].barh(imp_df["feature"], imp_df["importance"], color="slateblue")
    axes3[1].set_title("Top 10 Churn Predictors (Random Forest)")
    axes3[1].set_xlabel("Feature Importance")

    labels = ["Pure Python\n(estimated)", "Numba @njit\n(parallel=True)"]
    times = [mc_bench["python_estimated_ms"], mc_bench["numba_parallel_ms"]]
    bars = axes3[2].bar(labels, times, color=["#d95f02", "#1b9e77"])
    axes3[2].set_ylim(0, max(times) * 1.15)
    axes3[2].set_title(f"Monte Carlo LTV Speedup ({mc_bench['speedup_x']}x Faster)")
    axes3[2].set_ylabel("Runtime (ms)")
    for bar, val in zip(bars, times):
        axes3[2].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f} ms", ha="center", va="bottom")

    fig3.tight_layout()
    fig3_path = out / "03_churn_ml_and_benchmarks.png"
    fig3.savefig(fig3_path, dpi=150)
    plt.close(fig3)

    return {
        "cohort_survival_plot": str(fig1_path),
        "ols_arima_plot": str(fig2_path),
        "churn_benchmark_plot": str(fig3_path),
    }


def run_part_d(
    master_df: pd.DataFrame,
    retention_matrix: pd.DataFrame,
    part_b_res: Dict[str, Any],
    part_c_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute all Part D storage, parallel kernel, and visualization tasks."""
    fitted_hazard = part_b_res.get("survival", {}).get("fitted_monthly_hazard")
    mc_bench = benchmark_mc_kernels(master_df, fitted_monthly_hazard=fitted_hazard)
    structured_arr = build_structured_customer_array(master_df, mc_bench["mc_ltv"])
    storage_info = persist_memmap_and_hdf5(
        structured_arr=structured_arr,
        survival_matrix=part_c_res["ufuncs"]["survival_matrix"],
        cum_ltv_matrix=part_c_res["ufuncs"]["cum_ltv_matrix"],
        retention_matrix=retention_matrix,
    )
    plot_paths = generate_diagnostic_plots(
        master_df=master_df,
        retention_matrix=retention_matrix,
        part_b_res=part_b_res,
        part_c_res=part_c_res,
        mc_bench=mc_bench,
    )
    return {
        "structured_dtype_fields": list(CUSTOMER_RECORD_DTYPE.names),
        "structured_itemsize_bytes": int(CUSTOMER_RECORD_DTYPE.itemsize),
        "mc_benchmark": {k: v for k, v in mc_bench.items() if k != "mc_ltv"},
        "storage": storage_info,
        "plots": plot_paths,
    }
