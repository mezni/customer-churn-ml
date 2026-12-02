# Summary — Days 17–23 (Data, Features, Splitting, Regression, Classification, Trees)

Condensed notes for Stage 2 — Machine Learning Engineering.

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

## Day 20 — Training and Test Data

**Core idea:** We cannot know if a model generalizes unless we test it on data it has never seen. Split *before* any learned preprocessing, and reserve unseen data for final evaluation.

### Why split
- **Generalization** = performance on new, unseen customers, not memorized ones.
- A model that only performs well on its training data has not learned to predict churn.

### Training, validation, test datasets
| Dataset | Typical use | Purpose |
|---|---|---|
| **Training** | Learn model parameters | Fit the model |
| **Validation** | Compare models, tune hyperparameters/features | Development decisions |
| **Test** | Final evaluation on unseen data | Independent estimate of generalization |

**Rule:** Repeatedly evaluating on the test set leaks it into development. Use it *once*, at the end.

### Our strategy: 80% development / 20% test
- **80% development** — training + **5-fold cross-validation** for model selection.
- **20% final test** — held out until the final evaluation.
- More efficient than a separate validation set at our dataset size.

### Random sampling with `train_test_split`
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
```
| Parameter | Meaning |
|---|---|
| `X`, `y` | Features / target labels |
| `test_size=0.20` | 20% reserved for testing |
| `random_state=42` | Reproducible split (42 is arbitrary) |
| `stratify=y` | Preserve class proportions |

### Stratified sampling
- Churn is imbalanced (most customers do **not** churn).
- Without `stratify=y`, a small test set may contain too few churn examples → unreliable evaluation.
- `stratify=y` keeps approximately the same churn/non-churn ratio in train and test.

### Data leakage (critical)
- **Definition:** information not legitimately available at training time becomes accessible to the model.
- **Wrong flow:** scale/encode on the *full* dataset → then split. The scaler's mean/std already saw the test set.
- **Correct flow:**
```
Split first → fit transformations on TRAIN only → apply to test → train → evaluate
```
- Never use test labels to train or tune. Full preprocessing pipeline arrives on **Day 30**.

### Cross-validation fundamentals
- A single train/validation split can be lucky/unlucky; CV measures stability.
- **5-fold:** split development data into 5 folds → train on 4, validate on 1 → repeat 5× → average the scores.
- `KFold` vs `StratifiedKFold`:

| Method | Purpose |
|---|---|
| `KFold` | Folds without preserving class proportions |
| `StratifiedKFold` | Preserves class proportions (use for churn) |

```python
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

### Other splitting strategies
- **Group splitting** — one customer with multiple records must not appear in both train and test (prevents duplicate leakage).
- **Temporal splitting** — train on older data, test on newer data. Do **not** randomly split time-dependent data (future info could influence past predictions).

### Implementation (this repo)
- `src/churn_ml/data/splitting.py` — `split_dataset(df, test_size=0.20, random_state=42)`:
  - Requires a `Churn` column; drops `Churn` and `customerID` from `X`.
  - Maps target `No→0, Yes→1`; raises on invalid/ single-class targets.
  - Validates `0 < test_size < 1`; splits with `stratify=y` and a fixed `random_state`.
- `src/churn_ml/data/run_splitting.py` — reads cleaned CSV, creates deterministic features, splits, saves:
  - `data/processed/splits/train.csv`
  - `data/processed/splits/test.csv`
- `tests/unit/test_splitting.py` — checks shapes (80/20), `customerID` removed, target mapped to `{0,1}`.
- Commands: `uv run pytest`, then `uv run python -m churn_ml.data.run_splitting`.
- **Only** deterministic features are created here — no fitted encoder/scaler/imputer (those belong in the Day 30 training pipeline).

### Key concepts
| Concept | What to understand |
|---|---|
| Generalization | Performance on unseen data |
| Training set | Learns model parameters |
| Validation | Development decisions |
| Test set | Independent final evaluation |
| Random state | Reproducible random operations |
| Stratification | Preserve class proportions |
| Cross-validation | Evaluate across multiple folds |
| Data leakage | Unintended access to unavailable info |
| Group split | Keep related observations together |
| Temporal split | Respect chronological order |

### Knowledge check answers
1. Keep a test set → **evaluate performance on unseen data**.
2. Preserve churn proportions → **`stratify=y`**.
3. Fit `StandardScaler` → **using training data only**.
4. Random splitting bad for time data → **future info can influence past predictions**.

### Architecture after Day 20
```
Raw → Clean → Feature Engineering → Separate X/y → Stratified Split
    → Development 80% (5-fold CV → model selection → training) → Final model
    → Test 20% (held out) → Final evaluation
```
On **Day 30**: combine `ColumnTransformer` + `Pipeline` + `OneHotEncoder` + `StandardScaler` + `SimpleImputer` into one reusable, leakage-safe pipeline.

**Milestone:** Dataset is now properly prepared → begin actual ML algorithms on Day 21.

---

## Day 21 — Regression Fundamentals

**Core idea:** Regression predicts a **continuous numerical value**; classification predicts a **class**. Same dataset, different target and metrics. Our primary task stays churn classification, but we now add a second task — predicting `MonthlyCharges`.

### Regression vs classification
| | Regression | Classification |
|---|---|---|
| Predicts | Numerical value | Category/class |
| Example | `MonthlyCharges = $82.50` | `Churn = Yes` |
| Target here | `MonthlyCharges` | `Churn` |

Supervised learning gives historical `X` (features) and known `y` (outcomes); the model learns `ŷ = f(X)`.

### Linear regression
Simple linear regression (one feature):
```
y = β₀ + β₁x + ε        →        ŷ = β₀ + β₁x
```
| Symbol | Meaning |
|---|---|
| `y` / `ŷ` | Actual / predicted target |
| `β₀` | **Intercept** — prediction when all features are 0 |
| `β₁` | **Coefficient** — expected change in `ŷ` for a 1-unit feature increase (others held constant) |
| `ε` | Error term |

- Example (illustrative, not trained): `ŷ = 30 + 12·service_count` → 5 services → **$90**.
- Coefficient is a model relationship, **not necessarily causal**.

Multiple linear regression:
```
ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```
- Categorical features (Contract, InternetService) must be **encoded numerically** first (Day 30 pipelines).

### How a model learns
- **Residual** = `y − ŷ`. Positive → under-predicted; negative → over-predicted.
- **Loss function** measures prediction error; training minimizes it. Example **MSE**:
```
MSE = (1/n) Σ (yᵢ − ŷᵢ)²
```
- Why square? Signs don't cancel, large errors get penalized more, and it is optimization-friendly.
- **Ordinary Least Squares (OLS)** finds coefficients minimizing squared residuals. General models use **gradient descent**:
```
θ_new = θ_old − α·∇J(θ)
```
(`α` = learning rate, `J` = loss, `∇J` = gradient). Training is an optimization problem.

### Evaluation metrics
| Metric | Formula / meaning | Units | Sensitive to large errors |
|---|---|---|---|
| **MAE** | Mean of `|y − ŷ|` | Target units ($) | Less |
| **MSE** | Mean of `(y − ŷ)²` | Squared units | Yes |
| **RMSE** | `√MSE` | Target units ($) | Yes |
| **R²** | `1 − SS_res / SS_tot` | unitless | Depends |

- MAE → "predictions are off by ~$5 on average."
- RMSE returns to target units; useful for dollar error.
- R² = fraction of variance explained vs predicting the mean: `1.0` perfect, `0.5` partial, `0.0` = no better than mean, **negative = worse than mean** (possible on test data). It is **not** an accuracy percentage.

### Implementation (this repo)
- `src/churn_ml/regression/__init__.py`, `src/churn_ml/regression/train.py`:
  - `TARGET = "MonthlyCharges"`; baseline `FEATURES = ["tenure", "service_count"]` (numerical only).
  - `train_regression_model(df)` — validates required columns, drops missing rows, needs ≥5 records, does its **own** 80/20 `train_test_split(random_state=42)`, fits `LinearRegression`, returns model + metrics (`mae`, `mse`, `rmse`, `r2`).
- `main()` — loads cleaned data, calls `create_customer_features()`, prints metrics and `coef_`/`intercept_`.
- `tests/unit/test_regression.py` — model trains, all four metrics present, MAE/MSE/RMSE non-negative.
- Commands: `uv run python -m churn_ml.regression.train`, `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`.
- **Design note:** intentional learning baseline — numerical-only, no encoder/scaler, simple `dropna()`. The full leakage-safe pipeline is deferred to Day 30. The regression task uses its **own** split and must not reuse the churn target/metrics.

### Limitations of the baseline
| Limitation | Potential solution |
|---|---|
| Too few features | Feature engineering |
| Non-linear relationships | Trees / other non-linear models |
| Missing values | Imputation |
| Categorical features | One-hot encoding |
| Overfitting | Regularization + validation |
| Unstable predictions | Cross-validation + better feature selection |

### Key concepts
| Concept | Mastery question |
|---|---|
| Regression | What makes a problem regression? (continuous target) |
| Linear regression | What does the equation represent? |
| Coefficient | How does a feature affect predictions? |
| Intercept | Prediction when all features are zero |
| Residual | How is prediction error calculated? |
| MSE | Why square residuals? |
| MAE | How to interpret average absolute error? |
| RMSE | Why return to target units? |
| R² | What does a negative R² mean? |
| Optimization | How does a model learn its parameters? |

### Knowledge check answers
1. Regression problem → **predict monthly customer charges**.
2. Coefficient → **expected change in prediction per one-unit feature increase, others held constant**.
3. MAE → **average absolute prediction error**.
4. Negative test R² → **model performs worse than predicting the test target mean**.

### Architecture after Day 21
```
Cleaned Data → Feature Engineering → Select regression features → Select target (MonthlyCharges)
    → Train/Test Split → LinearRegression.fit → Predict → MAE, MSE, RMSE, R² → Evaluate baseline
```

**Note:** This is a **separate regression branch** from the churn classification pipeline; both share the same cleaned dataset and engineered features.

---

## Day 22 — Classification Fundamentals

**Core idea:** Classification predicts a **discrete class**. Our primary task returns: predict `Churn ∈ {No=0, Yes=1}` from customer features. Models estimate **probabilities**, then a **threshold** converts them into classes.

### Binary, multiclass, multilabel
| Type | Classes | Example |
|---|---|---|
| **Binary** | Two | Churn Yes/No — *our task* |
| **Multiclass** | More than two, one per observation | Ticket: Billing / Technical / Account |
| **Multilabel** | Multiple labels per observation | Ticket: Billing + Urgent + Review |

- Model estimates `P(y=1 | X)` — probability of churn given features.
- Many algorithms output probabilities first, then apply a decision rule for the class.

### Logistic regression (despite the name: classification)
- Linear regression outputs unrestricted values (`-0.25`, `1.30`) — invalid probabilities.
- **Sigmoid** squashes any real number into `(0, 1)`:
```
z = β₀ + β₁x₁ + ... + βₙxₙ
σ(z) = 1 / (1 + e^(−z))
P(Churn=1 | X) = σ(z)
```
- Sigmoid reference: `z=-4 → 0.018`, `z=0 → 0.500`, `z=4 → 0.982`.
- Output is a **probability**, not yet a class.

### Decision thresholds
```
ŷ = 1 if P(y=1|X) ≥ threshold  else 0     (default 0.5)
```
- Lower threshold (e.g. 0.3) → flags **more** churners (higher recall, more false alarms).
- Higher threshold → **fewer** flags (higher precision, more missed churners).
- Threshold is a **business policy**, informed by intervention cost and FP vs FN impact — not always 0.5.

### Confusion matrix
| | Predicted churn | Predicted no churn |
|---|---|---|
| **Actual churn** | True Positive (TP) | False Negative (FN) |
| **Actual no churn** | False Positive (FP) | True Negative (TN) |

- **TP** correctly flagged churner · **TN** correctly cleared stayer.
- **FP** false alarm (stayed, predicted churn) · **FN** missed churner (left, predicted stay).
- In churn, **FN** is costly — we miss customers who actually leave.

### Evaluation metrics
| Metric | Formula | Business meaning |
|---|---|---|
| **Accuracy** | `(TP+TN) / total` | Overall correctness — **misleading under imbalance** |
| **Precision** | `TP / (TP+FP)` | Reliability of churn alerts (fewer false alarms) |
| **Recall** | `TP / (TP+FN)` | Fraction of actual churners detected |
| **F1** | `2·(P·R)/(P+R)` | Harmonic balance of precision & recall |

- A model predicting "No churn" always can score ~90% accuracy but detect **zero** churners — hence precision/recall/F1.
- For churn, watch **recall** and **F1**; the best metric depends on missed-churner cost vs intervention cost.

### Implementation (this repo)
- `src/churn_ml/classification/__init__.py`, `src/churn_ml/classification/train.py`:
  - `TARGET = "Churn"`; baseline `FEATURES = ["tenure", "MonthlyCharges", "service_count"]` (numerical only).
  - `train_classification_model(df)` — trains `LogisticRegression`, returns `(model, metrics, probabilities)`.
  - Metrics: `accuracy`, `precision`, `recall`, `f1` via Scikit-learn, plus `confusion_matrix` and `classification_report`.
  - `probabilities = model.predict_proba(X_test)[:, 1]` → class-1 (churn) probability; `predict()` applies default ~0.5 threshold.
- `tests/unit/test_classification.py` — model trains, all four metrics present, `len(probabilities) == 20`, probabilities ∈ [0, 1].
- Commands: `uv run python -m churn_ml.classification.train`, `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`.
- **Design note:** numerical-only learning baseline; encoding/imputation/full pipeline deferred to Day 30. The classifier uses its **own** split and its own target/metrics.

### Architecture decision: threshold = business policy
Separate three concerns so policy can change **without retraining**:
1. Model probability estimation.
2. Decision-threshold configuration.
3. Business action / retention workflow.

### Key concepts
| Concept | Mastery requirement |
|---|---|
| Binary classification | Explain two-class prediction |
| Multiclass classification | Explain >2 classes |
| Logistic regression | Purpose and probability output |
| Sigmoid | Converts reals to probabilities |
| Probability vs class | Distinguish score from decision |
| Threshold | How probabilities become classes |
| Confusion matrix | Identify TP, TN, FP, FN |
| Precision | Impact of false positives |
| Recall | Impact of false negatives |
| F1-score | Precision/recall balance |

### Knowledge check answers
1. Logistic regression predicts → **a probability for a class**.
2. False negative → **customer churns but model predicts no churn**.
3. Lower threshold → **usually more customers predicted to churn**.
4. Proportion of actual churners identified → **recall**.
5. Accuracy misleading because → **a model can predict the majority class and still score high**.

### Architecture after Day 22
```
Customer Data → Feature Engineering → Select X/y → Stratified Train/Test Split
    → LogisticRegression.fit (train) → Predict probabilities
    → Apply decision threshold → Predicted classes
    → Confusion matrix vs actual → Accuracy, Precision, Recall, F1
```

---

## Day 23 — Decision Trees

**Core idea:** A decision tree learns a sequence of **if/else rules** that partition customers into progressively purer churn groups. It is intuitive and captures non-linear patterns, but **overfits easily** without constraints.

### Tree terminology
| Component | Meaning |
|---|---|
| **Root node** | First node; holds the full training population |
| **Decision node** | Node where the data is split |
| **Branch** | Outcome of a decision |
| **Leaf node** | Terminal node producing the prediction |
| **Depth** | Edges from root to node |
| **Split** | Division of observations on a feature condition |

- Example rules: `tenure ≤ 12?` → `contract = month-to-month?` → high/low churn risk.
- Works for both classification (`DecisionTreeClassifier`) and regression (`DecisionTreeRegressor`).

### How it learns: impurity + information gain
The algorithm tries feature/threshold splits and picks the one that best separates classes.

**Gini impurity** — class mixing within a group:
```
Gini = 1 − Σ pᵢ²
```
- Binary range: `0` = pure (all one class), `0.5` = evenly mixed (max).
- Pure example (10 churn / 0 stay): `Gini = 0`; balanced (5/5): `Gini = 0.5`.

**Entropy** — uncertainty from information theory:
```
Entropy = −Σ pᵢ log₂(pᵢ)
```
| Property | Gini | Entropy |
|---|---|---|
| Pure group | 0 | 0 |
| Balanced binary | 0.5 | 1 |
| Computation | Simpler | Uses logs |
| Common use | CART default | Information gain |

**Information gain** — uncertainty reduction from a split:
```
IG = Entropy(parent) − WeightedEntropy(children)
E_children = (N_L/N)·E_L + (N_R/N)·E_R
```
- Example: parent entropy 1.0, two children ~0.722 → `IG ≈ 0.278` bits.
- Higher IG = better split. Gini trees use impurity reduction (same underlying idea).
- Process repeats on child nodes until a stopping condition is met.

### Controlling overfitting
An unrestricted tree can memorize training data (great train score, poor test score).
| Hyperparameter | Purpose |
|---|---|
| `max_depth` | Maximum tree depth |
| `min_samples_split` | Minimum samples to split a node |
| `min_samples_leaf` | Minimum samples per leaf |
| `max_leaf_nodes` | Max number of leaves |
| `criterion` | `gini` or `entropy` |
| `ccp_alpha` | Cost-complexity pruning strength |

- **Pruning:** larger `ccp_alpha` removes branches that add complexity without generalizing.
- **Underfit** = poor train + poor test; **good fit** = good train + good test; **overfit** = very good train + poor test.
- Goal is **generalization**, not maximum training accuracy. Systematic tuning arrives Day 29.

### Scaling vs encoding
- Trees split on **thresholds**, so feature scaling is generally **unnecessary** (ordering/partitions unchanged).
- Categorical features still need **numeric encoding** for Scikit-learn.
- Architectural point: **scaling is algorithm-dependent; encoding is still required.**

### Implementation (this repo)
- `src/churn_ml/classification/decision_tree.py` — `train_decision_tree(df)`:
  - Same `FEATURES = ["tenure", "MonthlyCharges", "service_count"]`, `TARGET = "Churn"` as Day 22.
  - Baseline estimator:
    ```python
    DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42,
    )
    ```
  - Reports train/test accuracy, precision, recall, F1, confusion matrix, `feature_importances_`, and `export_text` rules.
- `tests/unit/test_decision_tree.py` — tree trains, 3 feature importances, metrics present.
- Commands: `uv run python -m churn_ml.classification.decision_tree`, `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`.
- **Fair comparison:** same observations, same train/test split, same metrics as logistic regression.

### Feature importance caveats
- `model.feature_importances_` = aggregated impurity reduction per feature.
- **Not causality**; correlated features share/distort importance; impurity-based scores can favor high-cardinality features; low importance ≠ no business value.

### Decision Tree vs Logistic Regression
| Characteristic | Logistic Regression | Decision Tree |
|---|---|---|
| Boundary | Linear | Rule-based partitions |
| Scaling | Often beneficial | Generally unnecessary |
| Non-linear patterns | Needs transformations | Learns natively |
| Interpretability | Coefficients / odds ratios | Decision rules |
| Overfitting risk | Depends on regularization | High without constraints |
| Output | Class probabilities | Class probabilities |
| Main controls | Regularization strength | Depth, splits, leaf size, pruning |

- **Never select a model on training accuracy alone.** Example: LR 80/79 (train/test) vs tree 99/74 → tree is memorizing.
- Rigorous comparison requires identical partitions and equivalent preprocessing (centralized in Day 30 pipelines).

### Key concepts
| Concept | Mastery requirement |
|---|---|
| Tree architecture | Root, decision, branch, leaf |
| Gini impurity | Measures class mixing |
| Entropy | Measures uncertainty |
| Information gain | Uncertainty reduction after split |
| Feature selection | Choose split with best purity gain |
| Overfitting / pruning | Constrain complexity, generalize |
| Feature importance | Impurity reduction, not causation |
| Tree vs Logistic | Tradeoffs in interpretability and fit |

### Knowledge check answers
1. Root node → **contains the initial dataset before the first split**.
2. Gini impurity → **how mixed the classes are within a group**.
3. Information gain → **reduction in uncertainty after a split**.
4. Depth limit → **`max_depth`**.
5. Unrestricted tree overfits → **creates overly specific rules that memorize training observations**.

### Architecture after Day 23
```
Cleaned Data → Feature Engineering → Select X/y → Stratified Train/Test Split
    ├── LogisticRegression → predictions ─┐
    └── DecisionTree       → predictions ─┤
                                          ▼
                         Evaluate (train & test): accuracy, precision, recall, F1
                                          ▼
                                Select candidate model
```

---

## Key takeaways
1. **Data quality > model complexity.**
2. **Separate responsibilities:** loading, cleaning, validation, feature creation, splitting, and (later) preprocessing pipelines.
3. **Preserve raw data**; write outputs to `data/interim/` and `data/processed/`.
4. **Investigate before deleting/altering** — missing values, duplicates, outliers.
5. **Split before fitting anything learned.** Fit transformations on training data only; never tune or train on test data.
6. **Stratify classification splits** and use `random_state` for reproducibility.
7. **Respect data structure** — group related records, keep time-ordered data chronological.
8. **Regression vs classification** — continuous target vs class; metrics and target differ per task.
9. **Evaluate with the right lens** — MAE/RMSE for dollar error, R² for variance explained; baseline first, then improve.
10. **Classification: probability then threshold.** Accuracy misleads under imbalance — track precision, recall, F1; treat the threshold as business policy.
11. **Decision trees trade interpretability for overfitting risk.** Constrain depth/leaf size and prune; judge by test performance, never training accuracy alone.
12. **Test and document** — unit tests for transformations; reports from real results.
