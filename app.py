"""
Interactive Streamlit Dashboard: SaaS Customer Churn Survival, Cohort Retention & LTV Suite.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from saas_analytics.part_b_modeling import build_survival_design_df

st.set_page_config(
    page_title="SaaS Churn Survival, Cohort Retention & LTV Suite",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_datasets():
    proc = ROOT / "data" / "processed"
    master_df = pd.read_csv(proc / "master_customers.csv")
    cohort_df = pd.read_csv(proc / "cohort_retention_matrix.csv", index_col=0)
    mrr_df = pd.read_csv(proc / "monthly_mrr.csv")
    summary = json.loads((ROOT / "outputs" / "summary_report.json").read_text(encoding="utf-8"))
    catalyst_path = ROOT / "outputs" / "catalyst_plan.txt"
    catalyst_text = catalyst_path.read_text(encoding="utf-8") if catalyst_path.exists() else ""
    return master_df, cohort_df, mrr_df, summary, catalyst_text


@st.cache_resource
def load_trained_models():
    m_dir = ROOT / "outputs" / "models"
    return {
        "rf_churn": joblib.load(m_dir / "churn_rf_pipeline.joblib"),
        "lr_churn": joblib.load(m_dir / "churn_lr_pipeline.joblib"),
        "gbr_ltv": joblib.load(m_dir / "ltv_gbr_pipeline.joblib"),
        "weibull_aft": joblib.load(m_dir / "weibull_aft_model.joblib"),
        "km_curves": joblib.load(m_dir / "km_curves.joblib"),
    }


def main() -> None:
    st.title("SaaS Customer Churn Survival, Cohort Retention & LTV Suite")
    st.caption("Interactive B2B SaaS Analytics Dashboard powered by trained scikit-learn, lifelines, Numba, PySpark, and PyTorch models.")

    required_files = [
        ROOT / "data" / "processed" / "master_customers.csv",
        ROOT / "outputs" / "models" / "churn_rf_pipeline.joblib",
        ROOT / "outputs" / "models" / "weibull_aft_model.joblib",
        ROOT / "outputs" / "summary_report.json",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required_files if not p.exists()]
    if missing:
        st.error(
            "Pipeline artifacts not found. Run `python run_pipeline.py` first to generate datasets and trained models.\n\n"
            f"Missing: {missing}"
        )
        st.stop()

    master_df, cohort_df, mrr_df, summary, catalyst_text = load_datasets()
    models = load_trained_models()

    # Sidebar Global Filters
    st.sidebar.header("Segment Filters")
    selected_plans = st.sidebar.multiselect(
        "Plan Tier",
        options=sorted(master_df["plan_tier"].unique()),
        default=sorted(master_df["plan_tier"].unique()),
    )
    selected_cycles = st.sidebar.multiselect(
        "Billing Cycle",
        options=sorted(master_df["billing_cycle"].unique()),
        default=sorted(master_df["billing_cycle"].unique()),
    )
    selected_regions = st.sidebar.multiselect(
        "Region",
        options=sorted(master_df["region"].unique()),
        default=sorted(master_df["region"].unique()),
    )

    filtered_df = master_df[
        master_df["plan_tier"].isin(selected_plans)
        & master_df["billing_cycle"].isin(selected_cycles)
        & master_df["region"].isin(selected_regions)
    ]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Churn Analysis",
            "2. Cohort Retention & Survival",
            "3. Live Churn & LTV Predictor",
            "4. Model Diagnostics & Spark",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Churn Analysis & KPIs
    # -----------------------------------------------------------------------
    with tab1:
        total_cust = len(filtered_df)
        churned_cust = int(filtered_df["churned"].sum()) if total_cust else 0
        active_cust = total_cust - churned_cust
        churn_pct = (100.0 * churned_cust / total_cust) if total_cust else 0.0
        total_mrr = float(filtered_df["mrr"].sum()) if total_cust else 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Customers", f"{total_cust:,}")
        c2.metric("Active Customers", f"{active_cust:,}")
        c3.metric("Churned Customers", f"{churned_cust:,}")
        c4.metric("Overall Churn Rate", f"{churn_pct:.2f}%")
        c5.metric("Total Segment MRR", f"${total_mrr:,.0f}")

        if total_cust == 0:
            st.warning("No records match the current filter selection.")
        else:
            col_a, col_b = st.columns(2)
            with col_a:
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                counts = (
                    filtered_df.assign(Status=np.where(filtered_df["churned"] == 1, "Churned", "Active"))
                    .groupby(["plan_tier", "Status"], as_index=False)["customer_id"]
                    .count()
                    .rename(columns={"customer_id": "Customers"})
                )
                sns.barplot(
                    data=counts,
                    x="plan_tier",
                    y="Customers",
                    hue="Status",
                    palette={"Active": "#1b9e77", "Churned": "#d95f02"},
                    ax=ax,
                )
                ax.set_title("Active vs Churned Customers by Plan Tier")
                ax.set_xlabel("Plan Tier")
                ax.set_ylabel("Customer Count")
                st.pyplot(fig)
                plt.close(fig)

            with col_b:
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                rate_df = (
                    filtered_df.groupby(["plan_tier", "billing_cycle"], as_index=False)["churned"]
                    .mean()
                    .assign(churn_pct=lambda d: d["churned"] * 100.0)
                )
                sns.barplot(
                    data=rate_df,
                    x="plan_tier",
                    y="churn_pct",
                    hue="billing_cycle",
                    ax=ax,
                )
                ax.set_title("Churn Rate (%) by Plan & Billing Cycle")
                ax.set_xlabel("Plan Tier")
                ax.set_ylabel("Churn Rate (%)")
                ax.set_ylim(0, 100)
                st.pyplot(fig)
                plt.close(fig)

            st.subheader("Segment Breakdown Table")
            seg_table = (
                filtered_df.groupby(["plan_tier", "billing_cycle"], as_index=False)
                .agg(
                    total=("customer_id", "count"),
                    churned=("churned", "sum"),
                    avg_mrr=("mrr", "mean"),
                    avg_tenure=("tenure_months", "mean"),
                    avg_ltv=("ltv_realized", "mean"),
                )
                .assign(
                    active=lambda d: d["total"] - d["churned"],
                    churn_pct=lambda d: (100.0 * d["churned"] / d["total"]).round(2),
                    avg_mrr=lambda d: d["avg_mrr"].round(2),
                    avg_tenure=lambda d: d["avg_tenure"].round(2),
                    avg_ltv=lambda d: d["avg_ltv"].round(2),
                )
            )
            st.dataframe(seg_table, width="stretch")

    # -----------------------------------------------------------------------
    # TAB 2: Cohort Retention & Kaplan-Meier Survival Analysis
    # -----------------------------------------------------------------------
    with tab2:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Monthly Cohort Retention Heatmap")
            max_m = st.slider("Months to display in Cohort Heatmap", min_value=6, max_value=min(24, cohort_df.shape[1]), value=min(12, cohort_df.shape[1]))
            fig, ax = plt.subplots(figsize=(7.5, 5.0))
            sns.heatmap(
                cohort_df.iloc[:, :max_m],
                cmap="YlGnBu",
                vmin=0,
                vmax=100,
                annot=max_m <= 12,
                fmt=".0f",
                ax=ax,
                cbar_kws={"label": "Retention (%)"},
            )
            ax.set_xlabel("Tenure Month")
            ax.set_ylabel("Signup Cohort")
            st.pyplot(fig)
            plt.close(fig)

        with col_right:
            st.subheader("Kaplan-Meier Survival Curves (`lifelines`)")
            km_curves = models["km_curves"]
            tiers_to_plot = st.multiselect(
                "Select Survival Curves",
                options=list(km_curves.keys()),
                default=["Enterprise", "Growth", "Starter"],
            )
            fig, ax = plt.subplots(figsize=(7.5, 5.0))
            for label in tiers_to_plot:
                c = km_curves[label]
                t = np.array(c["timeline"])
                s = np.array(c["survival"]) * 100.0
                lo = np.array(c["ci_lower"]) * 100.0
                hi = np.array(c["ci_upper"]) * 100.0
                med = f" (median={c['median_months']:.0f}m)" if c["median_months"] is not None else " (median > 24m)"
                ax.step(t, s, where="post", linewidth=2.2, label=f"{label}{med}")
                ax.fill_between(t, lo, hi, step="post", alpha=0.15)
            ax.set_xlabel("Tenure (Months)")
            ax.set_ylabel("Survival Probability (%)")
            ax.set_ylim(0, 105)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

            surv_diag = summary["part_b"]["survival_diagnostics"]
            st.info(
                f"Fitted **Weibull AFT Concordance Index**: `{surv_diag['concordance_index']}` | "
                f"Estimated Shape `rho`: `{surv_diag['weibull_rho']}`"
            )

    # -----------------------------------------------------------------------
    # TAB 3: Live Customer Churn, Survival & LTV Prediction
    # -----------------------------------------------------------------------
    with tab3:
        st.subheader("Predict Churn Risk, Survival Curve & Lifetime Value for a Customer")
        st.write("Adjust customer attributes below. Predictions are generated live by the trained scikit-learn Pipelines and fitted `lifelines` Weibull AFT model.")

        with st.form("customer_predict_form"):
            r1c1, r1c2, r1c3 = st.columns(3)
            plan_tier = r1c1.selectbox("Plan Tier", ["Starter", "Growth", "Enterprise"], index=1)
            billing_cycle = r1c2.selectbox("Billing Cycle", ["Monthly", "Annual"], index=0)
            company_size = r1c3.selectbox("Company Size", ["SMB", "Mid-Market", "Enterprise"], index=1)

            r2c1, r2c2, r2c3 = st.columns(3)
            region = r2c1.selectbox("Region", ["North America", "Europe", "APAC", "LATAM"], index=0)
            industry = r2c2.selectbox("Industry", ["FinTech", "HealthTech", "E-Commerce", "EdTech", "Logistics"], index=0)
            acq_channel = r2c3.selectbox("Acquisition Channel", ["Organic", "Paid Search", "Outbound Sales", "Partner"], index=0)

            r3c1, r3c2, r3c3, r3c4 = st.columns(4)
            seats = r3c1.number_input("Seats", min_value=1, max_value=300, value=20)
            mrr = r3c2.number_input("Monthly Recurring Revenue ($)", min_value=20.0, max_value=20000.0, value=650.0, step=25.0)
            avg_api_calls = r3c3.number_input("Avg Monthly API Calls", min_value=10, max_value=200000, value=5500, step=250)
            avg_active_users = r3c4.number_input("Avg Active Users", min_value=1, max_value=300, value=14)

            r4c1, r4c2, r4c3 = st.columns(3)
            avg_tickets = r4c1.slider("Avg Monthly Support Tickets", min_value=0.0, max_value=10.0, value=0.6, step=0.1)
            avg_nps = r4c2.slider("NPS Score (0–10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
            failed_payment_rate = r4c3.slider("Failed Payment Rate", min_value=0.0, max_value=1.0, value=0.04, step=0.02)

            submitted = st.form_submit_button("Predict Churn, Survival & LTV", type="primary")

        # Always compute live output on initial load + submit
        is_annual = 1 if billing_cycle == "Annual" else 0
        seat_util = min(1.0, max(0.0, avg_active_users / max(seats, 1)))
        api_per_seat = avg_api_calls / max(seats, 1)

        input_row = pd.DataFrame(
            [
                {
                    "seats": seats,
                    "mrr": mrr,
                    "avg_api_calls": float(avg_api_calls),
                    "avg_active_users": float(avg_active_users),
                    "avg_tickets": float(avg_tickets),
                    "avg_nps": float(avg_nps),
                    "api_calls_per_seat": float(api_per_seat),
                    "seat_utilization": float(seat_util),
                    "failed_payment_rate": float(failed_payment_rate),
                    "is_annual": is_annual,
                    "plan_tier": plan_tier,
                    "region": region,
                    "industry": industry,
                    "acquisition_channel": acq_channel,
                    "company_size": company_size,
                }
            ]
        )

        rf_prob = float(models["rf_churn"].predict_proba(input_row)[0, 1])
        lr_prob = float(models["lr_churn"].predict_proba(input_row)[0, 1])
        pred_ltv = float(models["gbr_ltv"].predict(input_row)[0])

        surv_cov = build_survival_design_df(input_row, include_targets=False)
        aft = models["weibull_aft"]
        pred_median_months = float(aft.predict_median(surv_cov).iloc[0])
        times = np.arange(1, 25, dtype=float)
        surv_curve = aft.predict_survival_function(surv_cov, times=times).iloc[:, 0].to_numpy() * 100.0

        verdict = "High Churn Risk (Likely to Churn)" if rf_prob >= 0.5 else "Healthy (Likely to Stay)"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Churn Verdict (RF)", verdict)
        m2.metric("Churn Probability (RF / LR)", f"{rf_prob*100:.1f}% / {lr_prob*100:.1f}%")
        m3.metric("Predicted Customer LTV", f"${max(0.0, pred_ltv):,.2f}")
        m4.metric("Expected Median Tenure", f"{min(pred_median_months, 120.0):.1f} months")

        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.plot(times, surv_curve, marker="o", linewidth=2.3, color="#1f77b4")
        ax.fill_between(times, 0, surv_curve, alpha=0.15, color="#1f77b4")
        ax.axhline(50.0, color="crimson", linestyle="--", linewidth=1.2, label="50% Survival Threshold")
        ax.set_title("Customer-Specific 24-Month Survival Probability Curve (Weibull AFT)")
        ax.set_xlabel("Months From Today")
        ax.set_ylabel("Retention Probability (%)")
        ax.set_ylim(0, 105)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    # -----------------------------------------------------------------------
    # TAB 4: Diagnostics, Benchmarks & PySpark Audit
    # -----------------------------------------------------------------------
    with tab4:
        st.subheader("Model Evaluation Metrics & Engineering Benchmarks")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Churn & LTV Model Metrics (Scikit-learn & PyTorch)**")
            st.json(
                {
                    "churn_sklearn": summary["part_b"]["churn_metrics"],
                    "ltv_sklearn": summary["part_b"]["ltv_metrics"],
                    "pytorch_dual_head": summary["part_e"]["dl_metrics"],
                }
            )
        with col2:
            st.markdown("**Statistical & Performance Diagnostics (OLS, ARIMA, Numba)**")
            st.json(
                {
                    "ols": summary["part_b"]["ols_diagnostics"],
                    "arima": summary["part_b"]["arima_diagnostics"],
                    "numba_parallel_benchmark": summary["part_d"]["mc_benchmark"],
                }
            )

        st.subheader("PySpark RDD Revenue & Churn Audit")
        st.dataframe(pd.DataFrame(summary["part_e"]["spark_rdd_audit"]), width="stretch")

        if catalyst_text:
            with st.expander("View PySpark Catalyst Execution Plan"):
                st.code(catalyst_text, language="text")


if __name__ == "__main__":
    main()
