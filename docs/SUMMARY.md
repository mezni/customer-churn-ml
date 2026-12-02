# Summary — Days 17–19 (Data Collection, Cleaning, Feature Engineering)

Condensed notes for Stage 2 — Machine Learning Engineering. Day 20 (data splitting) is previewed at the end.

---

## Day 17 — Data Collection and Exploration

**Core idea:** Model quality depends on data quality. A sophisticated algorithm cannot compensate for poor data.

### Data fundamentals
- **Data** = information from which an algorithm learns patterns. Each **row = observation**, each **column = characteristic or outcome**.
- Data types:
  - **Structured** — rows/columns with fixed schema (CSV, Excel, SQL). *Our churn dataset.*
  - **Semi-structured** — organizational markers, no fixed table (JSON, XML, logs).
  - **Unstructured** — no tabular structure (images, audio, text).
- Key terms:
  | Term | Meaning | Example |
  |---|---|---|
  | Dataset | Complete record collection | Customer dataset |
  | Observation | One record | One customer |
  | Feature | Input variable | `MonthlyCharges` |
  | Target (label) | Variable to predict | `Churn` |
  | Identifier | Unique record key | `customerID` |

**Important:** Identifiers should generally NOT be predictive features.

### Data collection
- Sources and tools: CSV (Pandas), database (SQLAlchemy), REST API (HTTP), warehouse (BigQuery/Snowflake, SQL), data lake (S3/Azure Blob), streaming (Kafka).
- We use the **IBM Telco Customer Churn** dataset: ~7,043 rows × 21 columns.
- Store the raw file at `data/raw/telco_customer_churn.csv` and **never modify raw data**.

### Ingestion architecture (separation of responsibilities)
```
External Source → Collection → Raw Storage → Loading → Validation → EDA → Quality Report
```
- Ingestion and exploration are separate responsibilities (easier to maintain and test).

### EDA essentials
- Load with Pandas; inspect `df.shape`, `df.dtypes`, `df.isnull().sum()`, `df.duplicated().sum()`, `df.describe()`, `df.describe(include="object")`.
- Distinguish **numerical** vs **categorical** variables and analyze the **target distribution** and **correlations**.

---

## Day 18 — Data Cleaning

**Core idea:** Real-world data is rarely model-ready. Cleaning makes data suitable for training without destroying meaning.

### Six data quality dimensions
| Dimension | Meaning |
|---|---|
| Completeness | Required values exist |
| Accuracy | Values reflect reality |
| Consistency | Common conventions followed |
| Validity | Values respect rules |
| Uniqueness | No duplicate records |
| Timeliness | Data is current |

### Cleaning workflow
```
Inspect schema → Missing values → Duplicates → Data types → Invalid values → Outliers → Apply rules → Validate → Save interim
```
**Principle:** Never delete or modify data without understanding *why* it is problematic.

### Missing values
- **MCAR** — missing independent of everything.
- **MAR** — missingness depends on *other observed* variables.
- **MNAR** — missingness depends on the missing value itself / unobserved factors.
- Strategies: drop rows, mean/median/mode/constant imputation, advanced imputation.
  - Use **median** for skewed numerics (robust to extremes).
- **Critical rule:** Imputation values must be learned from **training data only**, then reused. (Implemented properly with pipelines on Day 30.)

### Duplicates
- **Exact duplicate rows** — all columns match → safe to drop with `drop_duplicates()`.
- **Duplicate identifiers** — same ID with possibly different data → **investigate, do not auto-delete** (may be snapshots/updates/ingestion errors).

### Data types & invalid values
- Fix types with `pd.to_numeric(..., errors="coerce")` → invalid numeric values become `NaN` for later handling.
- The Telco `TotalCharges` column contains blanks (incl. zero-tenure customers) — investigate, don't blindly zero-fill.
- Invalid = violates business rules (negative tenure, `Churn` not in {Yes, No}). Distinguish from *unusual but valid*.
- Normalize categories with `.str.strip().str.title()`, only when semantics are equivalent.

### Outliers (IQR method)
- `IQR = Q3 − Q1`; bounds = `Q1 − 1.5·IQR`, `Q3 + 1.5·IQR`.
- **Outlier ≠ error.** Investigate business meaning before removal.

### Implementation (this repo)
- `src/churn_ml/data/loader.py` — `load_customer_data()` loads raw CSV, raises if missing.
- `src/churn_ml/data/cleaning.py`:
  - `clean_customer_data()` — trims columns, strips strings, title-cases `Churn`, coerces numerics, drops exact duplicates, resets index. No imputation/outlier removal.
  - `validate_customer_data()` — checks required columns, non-empty, unique non-null IDs, non-negative non-null `tenure`/`MonthlyCharges`, valid `Churn` ∈ {Yes, No}; `TotalCharges` may be missing (strategy deferred).
- `src/churn_ml/data/run_cleaning.py` — raw → clean → save to `data/interim/telco_customer_cleaned.csv`.
- **Cleaning vs validation** are separate responsibilities: cleaning normalizes; validation enforces requirements.

### Cleaning vs preprocessing
- **Cleaning:** fix inconsistencies, malformed records, duplicates, types, business rules.
- **Preprocessing:** encode, scale, transform distributions, imputation inside a fitted pipeline (Day 30).

### Testing
- Unit tests in `tests/unit/test_cleaning.py` protect cleaning rules from regressions.
- Run: `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`
- Produce `notebooks/02-data-cleaning.ipynb` + `docs/data-cleaning-report.md` from **actual results** (never invent stats).

### Knowledge check answers
1. Outlier → **investigate** before acting.
2. Median → robust to extreme values.
3. `errors="coerce"` → invalid numerics become missing (`NaN`).
4. Exact duplicates match all columns; identifiers may repeat with different data.
5. Keep raw unchanged → preserve source and reproducibility.

---

## Day 19 — Feature Engineering

**Core idea:** Good features beat fancy algorithms. Transform raw data into meaningful model inputs.

### Definitions
- **Feature engineering** = transforming raw data into useful input variables.
- Relationship: `f(X) → y`, where `X = features`, `y = Churn`, `f = model`.
- Exclude `customerID` (identifier) and `Churn` (target) from `X`.

### Feature types
- **Numerical**: discrete (counts) vs continuous (charges).
- **Categorical**: groups (Contract, PaymentMethod, InternetService, TechSupport).

### Encoding
| Technique | Use when | Notes |
|---|---|---|
| **One-Hot** | Nominal categorical inputs | Avoids artificial order; `pd.get_dummies` / `OneHotEncoder` |
| **Ordinal** | Categories have real order | Order must be meaningful |
| **Label** | Classification **target** | e.g. `No=0, Yes=1` via `.map()` |

### Scaling
- Needed for scale-sensitive algorithms (Logistic Regression w/ regularization, KNN, SVM, K-Means, PCA).
- **StandardScaler** — mean 0, std 1; sensitive to outliers.
- **MinMaxScaler** — usually [0, 1]; very sensitive to outliers.
- **Never fit scalers on the full dataset before splitting** → causes leakage. Fit on train only (pipelines Day 30).

### Feature creation
- `tenure_group` — bins `[-1, 12, 24, 48, ∞]` → New / Short / Medium / Long.
- `service_count` — count of subscribed services (`.eq("Yes").sum(axis=1)`).
- Beware: `"No internet service"` / `"No phone service"` ≠ missing.
- Other ideas: `TotalCharges / tenure` (undefined at tenure 0), interaction features (`tenure × MonthlyCharges`) — useful mainly for linear models; trees learn interactions themselves.
- Create features with **domain reasoning**, not volume.

### Feature selection
- **Filter** — statistical, model-agnostic (correlation, chi-square, ANOVA F, mutual information).
- **Wrapper** — repeated model training (RFE, Sequential Feature Selection); costly.
- **Embedded** — during training (L1 regularization, tree/forest importance).
- Feature importance ≠ causation; correlated features complicate interpretation.

### Data leakage (critical)
- Occurs when info unavailable at prediction time influences training/evaluation.
- Types: **target**, **temporal**, **preprocessing**, **duplicate** leakage.
- **Principle:** every feature must be available at prediction time.
- Watch for future info, test-derived statistics, target-revealing features, duplicate customers across splits.

### Implementation (this repo)
- `src/churn_ml/features/engineering.py`:
  - `create_customer_features()` — validates required columns, adds `tenure_group` and `service_count`.
  - `prepare_features_and_target()` — drops `Churn`/`customerID`, maps target to `{No:0, Yes:1}`, validates labels.
- `src/churn_ml/features/run_features.py` — cleaned → engineered → save `data/processed/customer_features.csv`.
- Tests: `tests/unit/test_features.py` (e.g. tenure group mapping New/Short/Long).
- **Intentional gap:** encoding/scaling are *not* yet in the production module — they belong after the train/test split (Day 30 pipelines).

### Knowledge check answers
1. Feature engineering → transform raw data into useful model inputs.
2. One-Hot → binary columns without artificial ordering.
3. Ordinal → when categories have meaningful order.
4. StandardScaler → approx. zero mean, unit variance.
5. Data leakage → unavailable/future info influences training or evaluation.
6. Exclude `customerID` → identifier, not predictive.

---

## Day 20 preview — Training and Test Data
Topics: why split; train/validation/test; holdout; random vs **stratified** sampling; cross-validation; leakage prevention; random seeds/reproducibility; `train_test_split`; dataset preparation pipeline.

**Milestone:** After Day 20 the dataset is properly prepared → begin actual ML algorithms on Day 21.

### Architecture target (where preprocessing fits)
```
Raw → Clean → Feature Creation → Train/Val/Test Split
    → Fit preprocessing on TRAIN only → Transform train/val/test → Train model
```
On **Day 30**: combine `ColumnTransformer` + `Pipeline` + `OneHotEncoder` + `StandardScaler` + `SimpleImputer` into one reusable, leakage-safe pipeline.

---

## Key takeaways
1. **Data quality > model complexity.**
2. **Separate responsibilities:** loading, cleaning, validation, feature creation, and (later) preprocessing pipelines.
3. **Preserve raw data**; write outputs to `data/interim/` and `data/processed/`.
4. **Investigate before deleting/altering** — missing values, duplicates, outliers.
5. **Prevent leakage** — fit transformations on training data only; use only prediction-time-available features.
6. **Test and document** — unit tests for transformations; reports from real results.
