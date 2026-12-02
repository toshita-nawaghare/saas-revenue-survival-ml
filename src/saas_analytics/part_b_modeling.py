"""
Part B: Statistical & Machine Learning Modeling (Unit II / CO2 - 6 Marks).

Implements:
1. Declarative Patsy design matrices (`patsy.dmatrices`) with:
   - Treatment contrast (`C(plan_tier, Treatment(reference="Starter"))`)
   - Sum contrast (`C(region, Sum)`)
   - Interaction terms (`plan_tier * seats`, `tenure_months:avg_tickets`)
2. statsmodels OLS for Customer LTV with full statistical diagnostics:
   - R-squared, Adjusted R-squared, F-test, AIC/BIC
   - Durbin-Watson autocorrelation, Jarque-Bera normality,
     Breusch-Pagan heteroscedasticity, and VIF multicollinearity check
3. statsmodels ARIMA on Monthly MRR time series with ADF stationarity test,
   Ljung-Box residual diagnostic, and 6-month forecast with 95% CI.
4. Leak-free scikit-learn Pipelines (`ColumnTransformer` + `Pipeline` +
   `StratifiedKFold` CV) for Churn Classification and LTV Regression.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from lifelines import KaplanMeierFitter, WeibullAFTFitter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


OLS_FORMULA = (
    "ltv_realized ~ "
    "C(plan_tier, Treatment(reference='Starter')) * seats "
    "+ C(region, Sum) "
    "+ is_annual "
    "+ tenure_months "
    "+ tenure_months:avg_tickets "
    "+ seat_utilization"
)


def fit_patsy_ols_with_diagnostics(master_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Build declarative Patsy design matrices with interactions & contrasts,
    fit statsmodels OLS, and compute standard regression diagnostics.
    """
    # Split before fitting to evaluate out-of-sample OLS generalization cleanly
    train_df, test_df = train_test_split(master_df, test_size=0.2, random_state=42)

    y_train, X_train = patsy.dmatrices(OLS_FORMULA, data=train_df, return_type="dataframe")
    # Reuse training design_info on test_df so factor levels match without leakage
    (y_test,) = patsy.build_design_matrices([y_train.design_info], test_df, return_type="dataframe")
    (X_test,) = patsy.build_design_matrices([X_train.design_info], test_df, return_type="dataframe")

    ols_model = sm.OLS(y_train.iloc[:, 0], X_train).fit()

    residuals = ols_model.resid.to_numpy()
    fitted = ols_model.fittedvalues.to_numpy()

    dw_stat = float(durbin_watson(residuals))
    jb_stat, jb_pval, skew, kurtosis = jarque_bera(residuals)
    bp_lm, bp_lm_pval, _, _ = het_breuschpagan(residuals, X_train.to_numpy())

    # Compute VIF for non-intercept columns
    X_arr = X_train.to_numpy()
    vif_rows: List[Dict[str, Any]] = []
    for idx, col in enumerate(X_train.columns):
        if col == "Intercept":
            continue
        vif_val = float(variance_inflation_factor(X_arr, idx))
        vif_rows.append({"feature": col, "vif": round(vif_val, 3)})

    test_preds = ols_model.predict(X_test).to_numpy()
    y_test_arr = y_test.iloc[:, 0].to_numpy()

    return {
        "formula": OLS_FORMULA,
        "design_columns": list(X_train.columns),
        "model": ols_model,
        "diagnostics": {
            "r2": round(float(ols_model.rsquared), 4),
            "adj_r2": round(float(ols_model.rsquared_adj), 4),
            "f_pvalue": float(ols_model.f_pvalue),
            "aic": round(float(ols_model.aic), 2),
            "bic": round(float(ols_model.bic), 2),
            "durbin_watson": round(dw_stat, 4),
            "jarque_bera_stat": round(float(jb_stat), 4),
            "jarque_bera_pval": float(jb_pval),
            "skewness": round(float(skew), 4),
            "kurtosis": round(float(kurtosis), 4),
            "breusch_pagan_lm": round(float(bp_lm), 4),
            "breusch_pagan_pval": float(bp_lm_pval),
            "test_r2": round(float(r2_score(y_test_arr, test_preds)), 4),
            "test_rmse": round(float(root_mean_squared_error(y_test_arr, test_preds)), 2),
        },
        "vif_table": pd.DataFrame(vif_rows),
        "residuals": residuals,
        "fitted": fitted,
        "y_test": y_test_arr,
        "test_preds": test_preds,
    }


def fit_arima_mrr_forecast(monthly_mrr_df: pd.DataFrame, forecast_steps: int = 6) -> Dict[str, Any]:
    """
    Fit statsmodels ARIMA(1, 1, 1) on monthly SaaS MRR, run ADF & Ljung-Box
    diagnostics, and produce a 6-month forecast with 95% confidence intervals.
    """
    df = monthly_mrr_df.sort_values("billing_date").reset_index(drop=True)
    series = pd.Series(df["total_mrr"].to_numpy(dtype=float), index=pd.DatetimeIndex(df["billing_date"]))

    # Drop trailing partial ramp-down month if synthetic observation window narrows sharply
    if len(series) > 6 and series.iloc[-1] < series.iloc[-2] * 0.5:
        series = series.iloc[:-1]

    adf_stat, adf_pval, _, _, _, _ = adfuller(series.to_numpy())
    arima_fit = ARIMA(series, order=(1, 1, 1)).fit()

    lb_df = acorr_ljungbox(arima_fit.resid, lags=[min(5, max(1, len(series) // 4))], return_df=True)
    lb_pval = float(lb_df["lb_pvalue"].iloc[0])

    fc = arima_fit.get_forecast(steps=forecast_steps)
    fc_mean = fc.predicted_mean
    fc_ci = fc.conf_int(alpha=0.05)

    return {
        "series": series,
        "model": arima_fit,
        "forecast_mean": fc_mean,
        "forecast_ci": fc_ci,
        "diagnostics": {
            "n_months": int(len(series)),
            "adf_stat": round(float(adf_stat), 4),
            "adf_pvalue": round(float(adf_pval), 4),
            "aic": round(float(arima_fit.aic), 2),
            "bic": round(float(arima_fit.bic), 2),
            "ljung_box_pvalue": round(lb_pval, 4),
        },
    }


def _build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for numeric & categorical features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )


def train_leakfree_ml_pipelines(master_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train leak-free scikit-learn Pipelines:
    1. Churn Classification (`LogisticRegression` & `RandomForestClassifier`)
    2. LTV Regression (`GradientBoostingRegressor`)
    All imputation, scaling, and encoding happen strictly inside Pipeline + CV folds.
    """
    numeric_features = [
        "seats",
        "mrr",
        "avg_api_calls",
        "avg_active_users",
        "avg_tickets",
        "avg_nps",
        "api_calls_per_seat",
        "seat_utilization",
        "failed_payment_rate",
        "is_annual",
    ]
    categorical_features = ["plan_tier", "region", "industry", "acquisition_channel", "company_size"]
    feature_cols = numeric_features + categorical_features

    X = master_df[feature_cols].copy()
    y_churn = master_df["churned"].astype(int).to_numpy()
    y_ltv = master_df["ltv_realized"].astype(float).to_numpy()

    X_train, X_test, yc_train, yc_test, yl_train, yl_test = train_test_split(
        X, y_churn, y_ltv, test_size=0.20, stratify=y_churn, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipeline = Pipeline(
        steps=[
            ("prep", _build_preprocessor(numeric_features, categorical_features)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    rf_pipeline = Pipeline(
        steps=[
            ("prep", _build_preprocessor(numeric_features, categorical_features)),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)),
        ]
    )

    lr_cv_auc = cross_val_score(lr_pipeline, X_train, yc_train, cv=cv, scoring="roc_auc")
    rf_cv_auc = cross_val_score(rf_pipeline, X_train, yc_train, cv=cv, scoring="roc_auc")

    lr_pipeline.fit(X_train, yc_train)
    rf_pipeline.fit(X_train, yc_train)

    lr_probs = lr_pipeline.predict_proba(X_test)[:, 1]
    rf_probs = rf_pipeline.predict_proba(X_test)[:, 1]
    rf_preds = (rf_probs >= 0.5).astype(int)

    fpr_lr, tpr_lr, _ = roc_curve(yc_test, lr_probs)
    fpr_rf, tpr_rf, _ = roc_curve(yc_test, rf_probs)

    # Extract readable feature importances from RandomForest inside Pipeline
    feature_names = rf_pipeline.named_steps["prep"].get_feature_names_out()
    importances = rf_pipeline.named_steps["clf"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    # Leak-free LTV regression pipeline (includes tenure_months as observed or exclude? Exclude leakage or include operational features)
    ltv_pipeline = Pipeline(
        steps=[
            ("prep", _build_preprocessor(numeric_features, categorical_features)),
            ("reg", GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.06, random_state=42)),
        ]
    )
    ltv_pipeline.fit(X_train, yl_train)
    ltv_preds = ltv_pipeline.predict(X_test)

    return {
        "feature_cols": feature_cols,
        "lr_pipeline": lr_pipeline,
        "rf_pipeline": rf_pipeline,
        "ltv_pipeline": ltv_pipeline,
        "churn_metrics": {
            "lr_cv_auc_mean": round(float(lr_cv_auc.mean()), 4),
            "rf_cv_auc_mean": round(float(rf_cv_auc.mean()), 4),
            "lr_test_auc": round(float(roc_auc_score(yc_test, lr_probs)), 4),
            "rf_test_auc": round(float(roc_auc_score(yc_test, rf_probs)), 4),
            "rf_test_pr_auc": round(float(average_precision_score(yc_test, rf_probs)), 4),
            "rf_test_f1": round(float(f1_score(yc_test, rf_preds)), 4),
        },
        "ltv_metrics": {
            "test_r2": round(float(r2_score(yl_test, ltv_preds)), 4),
            "test_rmse": round(float(root_mean_squared_error(yl_test, ltv_preds)), 2),
            "test_mae": round(float(mean_absolute_error(yl_test, ltv_preds)), 2),
        },
        "roc_curves": {
            "lr": (fpr_lr, tpr_lr),
            "rf": (fpr_rf, tpr_rf),
        },
        "feature_importance": importance_df,
        "y_churn_test": yc_test,
        "rf_test_probs": rf_probs,
    }


def build_survival_design_df(df: pd.DataFrame, include_targets: bool = True) -> pd.DataFrame:
    """Build clean covariate DataFrame for `lifelines.WeibullAFTFitter`."""
    out = pd.DataFrame(
        {
            "is_annual": df["is_annual"].astype(float),
            "seats": df["seats"].astype(float),
            "avg_tickets": df["avg_tickets"].fillna(0.0).astype(float),
            "seat_utilization": df["seat_utilization"].fillna(0.5).astype(float),
            "failed_payment_rate": df["failed_payment_rate"].fillna(0.0).astype(float),
            "plan_growth": (df["plan_tier"] == "Growth").astype(float),
            "plan_enterprise": (df["plan_tier"] == "Enterprise").astype(float),
        },
        index=df.index,
    )
    if include_targets:
        out["tenure_months"] = df["tenure_months"].astype(float)
        out["churned"] = df["churned"].astype(int)
    return out


def fit_lifelines_survival_models(master_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Fit genuine survival analysis models on right-censored `(tenure_months, churned)` data:
    1. `KaplanMeierFitter` overall and per `plan_tier` (empirical survival + 95% CI).
    2. `WeibullAFTFitter` parametric survival regression estimating per-customer
       median survival months, scale/shape parameters, and monthly hazard rates.
    """
    km_curves: Dict[str, Dict[str, Any]] = {}
    for label, subset in [("All Customers", master_df)] + [
        (tier, master_df.loc[master_df["plan_tier"] == tier])
        for tier in ["Enterprise", "Growth", "Starter"]
    ]:
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=subset["tenure_months"].astype(float),
            event_observed=subset["churned"].astype(int),
            label=label,
        )
        sf = kmf.survival_function_
        ci = kmf.confidence_interval_
        km_curves[label] = {
            "timeline": sf.index.to_numpy(dtype=float).tolist(),
            "survival": sf[label].to_numpy(dtype=float).tolist(),
            "ci_lower": ci[f"{label}_lower_0.95"].to_numpy(dtype=float).tolist(),
            "ci_upper": ci[f"{label}_upper_0.95"].to_numpy(dtype=float).tolist(),
            "median_months": None if np.isinf(kmf.median_survival_time_) else float(kmf.median_survival_time_),
        }

    surv_df = build_survival_design_df(master_df, include_targets=True)
    aft = WeibullAFTFitter(penalizer=0.01)
    aft.fit(surv_df, duration_col="tenure_months", event_col="churned")

    # Extract fitted Weibull shape (rho) and per-customer scale/hazard from data
    cov_df = surv_df.drop(columns=["tenure_months", "churned"])
    median_months = np.clip(aft.predict_median(cov_df).to_numpy(dtype=float), 1.0, 120.0)
    rho = float(np.exp(aft.params_.loc[("rho_", "Intercept")]))
    scale_inv = (np.log(2.0) ** (1.0 / rho)) / median_months
    monthly_hazard = np.clip(1.0 - (0.5 ** (1.0 / median_months)), 0.002, 0.50)

    return {
        "km_curves": km_curves,
        "weibull_aft": aft,
        "concordance_index": round(float(aft.concordance_index_), 4),
        "weibull_rho": round(rho, 4),
        "fitted_median_months": median_months,
        "fitted_scale_inv": scale_inv,
        "fitted_monthly_hazard": monthly_hazard,
    }


def run_part_b(
    master_df: pd.DataFrame,
    monthly_mrr_df: pd.DataFrame,
    models_dir: str | Path = "outputs/models",
) -> Dict[str, Any]:
    """Execute all Part B statistical, survival & ML models and save artifacts."""
    ols_res = fit_patsy_ols_with_diagnostics(master_df)
    arima_res = fit_arima_mrr_forecast(monthly_mrr_df, forecast_steps=6)
    ml_res = train_leakfree_ml_pipelines(master_df)
    survival_res = fit_lifelines_survival_models(master_df)

    out_models = Path(models_dir)
    out_models.mkdir(parents=True, exist_ok=True)
    joblib.dump(ml_res["lr_pipeline"], out_models / "churn_lr_pipeline.joblib")
    joblib.dump(ml_res["rf_pipeline"], out_models / "churn_rf_pipeline.joblib")
    joblib.dump(ml_res["ltv_pipeline"], out_models / "ltv_gbr_pipeline.joblib")
    joblib.dump(survival_res["weibull_aft"], out_models / "weibull_aft_model.joblib")
    joblib.dump(survival_res["km_curves"], out_models / "km_curves.joblib")

    return {
        "ols": ols_res,
        "arima": arima_res,
        "ml": ml_res,
        "survival": survival_res,
    }
