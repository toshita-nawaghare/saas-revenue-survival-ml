# SaaS Customer Churn Survival, Cohort Retention & LTV Prediction

An end-to-end B2B SaaS analytics pipeline for modeling customer churn, cohort retention, monthly recurring revenue (MRR) trends, and customer lifetime value (LTV).

The project generates synthetic multi-table SaaS subscription data (`customers`, `subscriptions`, `usage_events`, `invoices`) and runs it through data ingestion, statistical modeling, vectorized survival analysis, HDF5/memmap persistence, PySpark ETL, and a multi-task PyTorch neural network.

---

## Project Structure

```text
Honors_Project/
├── README.md
├── requirements.txt
├── pyproject.toml
├── run_pipeline.py                        # Runs the full pipeline end to end
├── app.py                                 # Interactive Streamlit dashboard & live predictor
├── spark_saas_pkg/                        # Installable PySpark ETL & audit package (.whl)
│   ├── pyproject.toml
│   └── src/saas_spark_audit/
│       ├── __init__.py
│       └── etl_audit.py                   # RDD revenue audit, DataFrame ETL, Catalyst plans
├── src/saas_analytics/
│   ├── __init__.py
│   ├── data_generator.py                  # Synthetic 4-table B2B SaaS dataset generator
│   ├── part_a_wrangling.py                # OOP loaders, validation, joins, cohort pivot/melt
│   ├── part_b_modeling.py                 # Patsy OLS, ARIMA MRR forecast, sklearn pipelines
│   ├── part_c_numpy.py                    # Strided views, ufuncs, Numba @vectorize/@guvectorize
│   ├── part_d_storage_viz.py              # Structured dtypes, @njit Monte Carlo, memmap, HDF5, plots
│   └── part_e_pyspark_dl.py               # Spark feature handoff & dual-head PyTorch network
└── tests/
    ├── conftest.py
    └── test_all_parts.py                  # Unit and integration tests
```

---

## Pipeline Overview

1. **Data Generation & Wrangling (`data_generator.py`, `part_a_wrangling.py`)**
   - Generates 1,200 B2B SaaS accounts across 12 monthly cohorts with usage logs and billing records.
   - Uses an abstract loader hierarchy (`BaseDataLoader`, `CSVDataLoader`, `JSONDataLoader`, `LoaderFactory`) with custom validation exceptions (`IngestionError`, `SchemaMismatchError`, `DataValidationError`).
   - Joins all four tables into a customer-level feature table and builds wide/long cohort retention matrices.

2. **Statistical, Survival & Machine Learning Models (`part_b_modeling.py`)**
   - Fits a `statsmodels` OLS model for LTV using declarative Patsy formulas with `Treatment`/`Sum` contrasts and interaction terms (`plan_tier * seats`, `tenure_months:avg_tickets`), along with Durbin-Watson, Jarque-Bera, Breusch-Pagan, and VIF checks.
   - Fits `lifelines` `KaplanMeierFitter` survival curves (with 95% CI) and a `WeibullAFTFitter` survival regression model on right-censored tenure data.
   - Forecasts 6-month total MRR using `ARIMA(1, 1, 1)` with ADF and Ljung-Box diagnostics.
   - Trains leak-free scikit-learn `Pipeline` + `ColumnTransformer` models (`LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingRegressor`) with `StratifiedKFold` cross-validation.

3. **Vectorized Survival & Cashflow Curves (`part_c_numpy.py`)**
   - Compares C-order vs Fortran-order memory strides and builds zero-copy rolling API usage views via `sliding_window_view` (`np.shares_memory` verified).
   - Uses NumPy broadcasting, `np.add.reduceat`, `np.multiply.outer`, `np.add.accumulate`, and `np.maximum.accumulate` alongside Numba `@vectorize` (Weibull survival) and `@guvectorize` (discounted cumulative LTV curves).

4. **Parallel Simulation, Storage & Plots (`part_d_storage_viz.py`)**
   - Runs a parallel Monte Carlo LTV simulation with `@njit(parallel=True)` (`prange`) and benchmarks it against a pure-Python baseline.
   - Persists outputs to structured NumPy arrays, chunked out-of-core `np.memmap` files, and gzip-compressed `HDF5` groups.
   - Exports three multi-panel diagnostic figures to `outputs/plots/`.

5. **Distributed ETL & Deep Learning (`spark_saas_pkg/`, `part_e_pyspark_dl.py`)**
   - Packages the PySpark RDD and DataFrame ETL pipeline as a standalone `.whl` (`saas-spark-audit`) and captures Catalyst execution plans (`df.explain(mode="extended")`).
   - Trains a dual-head PyTorch MLP (`SaaSChurnLTVNet`) on the Spark-engineered features to jointly predict churn probability (`BCEWithLogitsLoss`) and customer LTV (`MSELoss`).

---

## Setup & Usage

> **Prerequisites:** Python 3.10+ and Java 17 (for PySpark).

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Build and install the PySpark audit wheel

```powershell
python -m build --no-isolation --wheel spark_saas_pkg
pip install --force-reinstall spark_saas_pkg\dist\saas_spark_audit-0.1.0-py3-none-any.whl
```

### 3. Run the pipeline

```powershell
python run_pipeline.py
```

Generated artifacts are saved to:
- `data/raw/` and `data/processed/` — synthetic and joined CSV tables
- `outputs/plots/` — cohort retention heatmap, survival curves, OLS/ARIMA diagnostics, ROC curves, and Numba benchmarks
- `outputs/storage/` — `saas_analytics.h5` and `cum_ltv_tensor.dat`
- `outputs/models/saas_churn_ltv_net.pt` — trained PyTorch checkpoint
- `outputs/catalyst_plan.txt` and `outputs/summary_report.json`

### 4. Launch the interactive Streamlit dashboard

```powershell
streamlit run app.py
```

### 5. Run tests

```powershell
pytest -v
```
