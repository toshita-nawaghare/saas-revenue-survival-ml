# SaaS Customer Churn Survival, Cohort Retention & LTV Prediction Suite

An end-to-end, beginner-friendly **B2B SaaS Analytics & Machine Learning** project engineered to cover all five syllabus units (**Units I–V / CO1–CO4**) cleanly, reproducibly, and offline.

---

## 1. Project Architecture

```text
Honors_Project/
├── README.md                              # Documentation & rubric mapping
├── requirements.txt                       # Python dependencies
├── pyproject.toml                         # Root package metadata
├── run_pipeline.py                        # One-command end-to-end runner
├── spark_saas_pkg/                        # Standalone PySpark package (.whl)
│   ├── pyproject.toml
│   ├── dist/                              # Built .whl artifact
│   └── src/saas_spark_audit/
│       ├── __init__.py
│       └── etl_audit.py                   # PySpark RDD, DataFrame ETL & Catalyst plan
├── src/saas_analytics/
│   ├── __init__.py
│   ├── data_generator.py                  # Synthetic 4-table B2B SaaS generator
│   ├── part_a_wrangling.py                # Part A: OOP, ABCs, Exceptions, Joins, Reshape
│   ├── part_b_modeling.py                 # Part B: Patsy OLS, ARIMA & Leak-free Sklearn
│   ├── part_c_numpy.py                    # Part C: Strides, Views, Ufuncs, @vectorize/@guvectorize
│   ├── part_d_storage_viz.py              # Part D: Structured dtypes, @njit, memmap, HDF5, Plots
│   └── part_e_pyspark_dl.py               # Part E: Packaged PySpark (.whl) -> PyTorch DL
├── tests/
│   ├── conftest.py
│   └── test_all_parts.py                  # Unit & integration tests for Parts A–E
├── data/                                  # Generated raw & processed CSV datasets
└── outputs/                               # Plots, HDF5/memmap files, Catalyst plan & JSON summary
```

---

## 2. 30-Mark Evaluation Rubric Mapping

| Rubric Module | Core Deliverables Implemented | File & Key Symbols |
|---|---|---|
| **Part A: OOP & Wrangling (6 Marks)** | Custom Exception hierarchy (`SaaSAnalyticsError`, `IngestionError`, `SchemaMismatchError`, `DataValidationError`), `BaseDataLoader(ABC)` + `CSVDataLoader` / `JSONDataLoader` + `LoaderFactory`, `SaaSAccount` class, relational joins across 4 tables, `pivot`/`melt` cohort retention reshape, Pandas GroupBy method chaining (`.pipe`, `.assign`, `.groupby`, `.agg`). | `src/saas_analytics/part_a_wrangling.py` (`SaaSDataPipeline`, `LoaderFactory`, `BaseDataLoader`) |
| **Part B: Statistical & ML Modeling (6 Marks)** | Declarative Patsy formula (`Treatment` & `Sum` contrasts + `plan_tier * seats` and `tenure_months:avg_tickets` interactions), `statsmodels` OLS with diagnostics (R², Adj R², DW, Jarque-Bera, Breusch-Pagan, VIF), `ARIMA(1,1,1)` with ADF + Ljung-Box + 6-month CI forecast, leak-free `ColumnTransformer` + `Pipeline` + `StratifiedKFold` CV. | `src/saas_analytics/part_b_modeling.py` (`fit_patsy_ols_with_diagnostics`, `fit_arima_mrr_forecast`, `train_leakfree_ml_pipelines`) |
| **Part C: NumPy Vectorization (6 Marks)** | C-order vs Fortran-order `strides` inspection, zero-copy `sliding_window_view` (`np.shares_memory` verified), broadcasting discounted cashflows, `np.add.reduceat`, `np.multiply.outer`, `np.add.accumulate`, `np.maximum.accumulate`, Numba `@vectorize` & `@guvectorize`. | `src/saas_analytics/part_c_numpy.py` (`weibull_survival_ufunc`, `gu_discounted_cum_ltv`, `inspect_memory_layout_and_rolling_views`) |
| **Part D: Storage & Visualization (6 Marks)** | Structured NumPy dtype (`CUSTOMER_RECORD_DTYPE`), `@njit(parallel=True)` `prange` Monte Carlo LTV simulator + Python speedup benchmark, out-of-core chunked `np.memmap`, gzip-compressed hierarchical `HDF5`, 3 multi-panel Seaborn/Matplotlib diagnostic figures. | `src/saas_analytics/part_d_storage_viz.py` (`monte_carlo_ltv_njit_parallel`, `persist_memmap_and_hdf5`, `generate_diagnostic_plots`) |
| **Part E: PySpark & Deep Learning (6 Marks)** | Packaged PySpark ETL/audit `.whl` (`saas-spark-audit`), RDD `filter`/`map`/`reduceByKey` audit, DataFrame joins & Window ranking, Catalyst execution plan (`df.explain(mode="extended")`), PyTorch dual-head `SaaSChurnLTVNet` trained on Spark-engineered features. | `spark_saas_pkg/src/saas_spark_audit/etl_audit.py` & `src/saas_analytics/part_e_pyspark_dl.py` (`SaaSChurnLTVNet`) |

---

## 3. Quick Start (Beginner-Friendly Guide)

### Step 1: Activate the Virtual Environment & Build/Install the PySpark `.whl`

```powershell
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Build the PySpark audit wheel (.whl) and install it
python -m build spark_saas_pkg
pip install --force-reinstall spark_saas_pkg\dist\saas_spark_audit-0.1.0-py3-none-any.whl
```

### Step 2: Run the Complete End-to-End Pipeline

```powershell
python run_pipeline.py
```

This automatically generates the 4 B2B SaaS datasets, runs Parts A through E, saves diagnostic plots in `outputs/plots/`, saves HDF5/memmap storage in `outputs/storage/`, saves the Catalyst plan in `outputs/catalyst_plan.txt`, and writes `outputs/summary_report.json`.

### Step 3: Run Unit & Integration Tests

```powershell
pytest -v
```
