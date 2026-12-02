"""
Part C: NumPy Vectorization & Numba Ufuncs (Unit III / CO3 - 6 Marks).

Implements:
1. ndarray Strides & Memory Layout (C-order vs Fortran-order inspection).
2. Zero-copy Strided Views (`sliding_window_view`) verified with `np.shares_memory`
   for 3-month rolling usage & churn-warning detection.
3. Broadcasting for vectorized `(n_customers, horizon_months)` discounted LTV cashflows.
4. NumPy ufunc methods:
   - `np.add.reduceat` for variable-length invoice summation per customer
   - `np.multiply.outer` for cohort-size x retention-curve projections
   - `np.add.accumulate` & `np.maximum.accumulate` for cumulative LTV & peak usage
5. Numba `@vectorize` (Weibull survival probability ufunc) and `@guvectorize`
   (generalized ufunc computing per-customer cumulative discounted LTV curves).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from numba import float64, guvectorize, vectorize
from numpy.lib.stride_tricks import sliding_window_view


# ---------------------------------------------------------------------------
# 1. Numba @vectorize and @guvectorize Kernels
# ---------------------------------------------------------------------------
@vectorize([float64(float64, float64, float64)], nopython=True)
def weibull_survival_ufunc(t_month: float, hazard_rate: float, shape_k: float) -> float:
    """
    Elementwise Weibull survival function:
        S(t) = exp(-(hazard_rate * t)^shape_k)
    Compiled as a native NumPy ufunc via Numba `@vectorize`.
    """
    if t_month <= 0.0:
        return 1.0
    rate = hazard_rate if hazard_rate > 1e-6 else 1e-6
    return float(np.exp(-((rate * t_month) ** shape_k)))


@guvectorize(
    [(float64[:], float64[:], float64, float64[:])],
    "(n),(n),()->(n)",
    nopython=True,
)
def gu_discounted_cum_ltv(
    mrr_arr: np.ndarray,
    survival_probs: np.ndarray,
    monthly_discount: float,
    out_cum_ltv: np.ndarray,
) -> None:
    """
    Generalized ufunc computing the cumulative discounted LTV curve over `n` months
    for each customer row:
        LTV(t) = sum_{m=0..t} mrr[m] * survival_probs[m] / (1 + d)^m
    """
    running = 0.0
    for m in range(mrr_arr.shape[0]):
        discount_factor = 1.0 / ((1.0 + monthly_discount) ** m)
        running += mrr_arr[m] * survival_probs[m] * discount_factor
        out_cum_ltv[m] = running


# ---------------------------------------------------------------------------
# 2. Strides, C/F Memory Order, Zero-Copy Sliding Windows
# ---------------------------------------------------------------------------
def inspect_memory_layout_and_rolling_views(usage_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Demonstrate C-order vs Fortran-order strides and zero-copy rolling window views
    on customer monthly API call matrices.
    """
    # Pivot to (n_customers, n_months) dense matrix (first 12 months)
    usage_sub = usage_df.loc[usage_df["month_index"] < 12]
    usage_pivot = (
        usage_sub.pivot(index="customer_id", columns="month_index", values="api_calls")
        .fillna(0.0)
        .sort_index()
    )

    c_matrix = np.ascontiguousarray(usage_pivot.to_numpy(dtype=np.float64))
    f_matrix = np.asfortranarray(c_matrix)

    # Zero-copy 3-month rolling window along axis=1 (months)
    rolling_view = sliding_window_view(c_matrix, window_shape=3, axis=1)
    assert np.shares_memory(c_matrix, rolling_view), "Rolling view must be zero-copy!"

    rolling_mean_3m = rolling_view.mean(axis=-1)
    # Flag customers whose final 3-month window dropped >25% vs first 3-month window
    drop_flags = rolling_mean_3m[:, -1] < (0.75 * np.maximum(rolling_mean_3m[:, 0], 1.0))

    return {
        "matrix_shape": c_matrix.shape,
        "c_strides": c_matrix.strides,
        "f_strides": f_matrix.strides,
        "is_c_contiguous": bool(c_matrix.flags["C_CONTIGUOUS"]),
        "is_f_contiguous": bool(f_matrix.flags["F_CONTIGUOUS"]),
        "rolling_view_shape": rolling_view.shape,
        "rolling_view_strides": rolling_view.strides,
        "shares_memory_zero_copy": bool(np.shares_memory(c_matrix, rolling_view)),
        "pct_usage_drop_customers": round(float(drop_flags.mean() * 100.0), 2),
        "rolling_mean_sample": rolling_mean_3m[:5, :3].round(1).tolist(),
    }


# ---------------------------------------------------------------------------
# 3. Broadcasting & ufunc Methods (reduceat, outer, accumulate)
# ---------------------------------------------------------------------------
def compute_ufunc_analytics(
    master_df: pd.DataFrame,
    invoices_df: pd.DataFrame,
    horizon_months: int = 24,
    monthly_discount: float = 0.01,
    fitted_scale_inv: np.ndarray | None = None,
    weibull_rho: float = 1.05,
) -> Dict[str, Any]:
    """
    Demonstrate NumPy broadcasting + ufunc `.reduceat`, `.outer`, `.accumulate`
    + Numba `@vectorize` & `@guvectorize`.
    """
    # A. np.add.reduceat on sorted variable-length customer invoices
    inv_sorted = invoices_df.sort_values(["customer_id", "month_index"]).reset_index(drop=True)
    cust_ids = inv_sorted["customer_id"].to_numpy(dtype=np.int64)
    amounts = np.where(
        inv_sorted["payment_status"].to_numpy() != "Failed",
        inv_sorted["amount_usd"].to_numpy(dtype=np.float64),
        0.0,
    )
    # Find starting row index of each customer segment
    _, start_indices = np.unique(cust_ids, return_index=True)
    reduceat_totals = np.add.reduceat(amounts, start_indices)

    # Verify reduceat matches pandas groupby sum exactly
    pd_totals = inv_sorted.assign(paid=amounts).groupby("customer_id")["paid"].sum().to_numpy()
    max_diff = float(np.max(np.abs(reduceat_totals - pd_totals)))

    # B. Broadcasting + Numba @vectorize Weibull survival curves (fitted via lifelines WeibullAFT)
    mrr_vec = master_df["mrr"].to_numpy(dtype=np.float64)
    if fitted_scale_inv is None:
        # Data-driven fallback from observed empirical churn rate per plan tier
        plan_rates = master_df.groupby("plan_tier")["churned"].mean().to_dict()
        hazard_vec = master_df["plan_tier"].map(plan_rates).to_numpy(dtype=np.float64) / 10.0
    else:
        hazard_vec = np.asarray(fitted_scale_inv, dtype=np.float64)

    months = np.arange(1, horizon_months + 1, dtype=np.float64)  # shape (H,)
    # Broadcast (N, 1) against (1, H) inside Numba @vectorize ufunc
    survival_matrix = weibull_survival_ufunc(months[None, :], hazard_vec[:, None], float(weibull_rho))

    # Pure NumPy broadcasting discounted cashflows & np.add.accumulate
    discount_vec = 1.0 / ((1.0 + monthly_discount) ** np.arange(horizon_months, dtype=np.float64))
    monthly_expected_rev = mrr_vec[:, None] * survival_matrix * discount_vec[None, :]
    cum_ltv_numpy = np.add.accumulate(monthly_expected_rev, axis=1)
    peak_monthly_rev = np.maximum.accumulate(monthly_expected_rev, axis=1)

    # C. Numba @guvectorize verification (must match cum_ltv_numpy)
    mrr_panel = np.broadcast_to(mrr_vec[:, None], survival_matrix.shape).copy()
    cum_ltv_gu = gu_discounted_cum_ltv(mrr_panel, survival_matrix, monthly_discount)
    gu_max_diff = float(np.max(np.abs(cum_ltv_numpy - cum_ltv_gu)))

    # D. np.multiply.outer for Cohort Size x Average Survival Curve projection
    cohort_sizes = master_df.groupby("cohort_month")["customer_id"].count().to_numpy(dtype=np.float64)
    mean_survival_curve = survival_matrix.mean(axis=0)
    projected_active_by_cohort = np.multiply.outer(cohort_sizes, mean_survival_curve)

    return {
        "reduceat_max_diff_vs_pandas": max_diff,
        "guvectorize_max_diff_vs_numpy": gu_max_diff,
        "survival_matrix": survival_matrix,
        "cum_ltv_matrix": cum_ltv_gu,
        "peak_monthly_rev_final": peak_monthly_rev[:, -1],
        "projected_active_by_cohort": projected_active_by_cohort,
        "mean_survival_curve": mean_survival_curve,
        "predicted_ltv_24m": cum_ltv_gu[:, -1],
    }


def run_part_c(
    master_df: pd.DataFrame,
    usage_df: pd.DataFrame,
    invoices_df: pd.DataFrame,
    fitted_scale_inv: np.ndarray | None = None,
    weibull_rho: float = 1.05,
) -> Dict[str, Any]:
    """Execute all Part C NumPy & Numba deliverables."""
    layout_info = inspect_memory_layout_and_rolling_views(usage_df)
    ufunc_info = compute_ufunc_analytics(
        master_df,
        invoices_df,
        fitted_scale_inv=fitted_scale_inv,
        weibull_rho=weibull_rho,
    )
    return {
        "layout": layout_info,
        "ufuncs": ufunc_info,
    }
