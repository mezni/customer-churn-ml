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

## Day 24 — Ensemble Learning

**Core idea:** Combining multiple models improves stability and generalization compared to single models.

### Learning objectives
By the end of Day 24, you should be able to:
1. Explain ensemble learning and why combining models can improve generalization.
2. Distinguish bagging from boosting.
3. Explain bootstrap sampling and feature randomness.
4. Understand how Random Forest makes predictions.
5. Explain Gradient Boosting at a conceptual level.
6. Train and evaluate a Random Forest churn classifier.
7. Compare Logistic Regression, Decision Tree, and Random Forest.
8. Understand OOB evaluation and feature importance limitations.

### What problem are we solving?
Imagine a telecom company wants to identify customers likely to cancel subscriptions.

A single decision tree might learn rules such as:
- IF tenure < 12 months AND Contract = Month-to-month THEN predict churn

But a single tree can be unstable — small changes in training data may produce a very different tree. This is called **high variance**. One tree may perform well on training data but poorly on unseen customers.

Our objective is to combine multiple trees so the final prediction is more stable.

### Ensemble learning
Ensemble learning combines predictions from multiple models to produce a final prediction.

**Single-model approach:**
```text
Customer data → Decision Tree → One prediction
```

**Ensemble approach:**
```text
Customer data → Tree 1 → Churn
                   → Tree 2 → No churn
                   → Tree 3 → Churn
                   → Voting / aggregation → Final prediction: Churn
```

For classification, ensembles can use:
- **Majority voting**: the most common predicted class wins.
- **Probability averaging**: average probabilities from all models, then select a class using a threshold.

Example:
```text
Tree	Probability of churn
Tree 1	0.80
Tree 2	0.65
Tree 3	0.75
Average	0.73
```
The ensemble estimates a 73% churn probability.

### Bagging vs. boosting
Two major ensemble techniques are bagging and boosting.

#### 4.1 Bagging — Bootstrap Aggregating
Bagging trains multiple models independently using different bootstrap samples of the training data.

A bootstrap sample is created by randomly selecting observations **with replacement**.

Suppose our training dataset contains 1,000 customers. Because sampling is performed with replacement:
- A customer can appear multiple times in one sample.
- Some customers will not appear in that sample.
- Different trees receive different training samples.

The models can be trained independently, making bagging suitable for **parallel execution**.

**Main objective:** Reduce variance and improve prediction stability.

#### 4.2 Boosting
Boosting trains models **sequentially**. Each new model focuses on correcting mistakes or residual errors made by the existing ensemble.

**Examples of boosting algorithms:**
- AdaBoost
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

#### 4.3 Comparison
| Property | Bagging | Boosting |
|---|---|---|
| Training | Independent | Sequential |
| Main objective | Reduce variance | Reduce bias and improve predictive performance |
| Data | Bootstrap samples | Reweighted observations or residual-driven updates |
| Parallel training | Generally yes | Generally sequential |
| Example | Random Forest | XGBoost |

### 5. Random Forest
Random Forest is an ensemble algorithm based on decision trees. It combines two techniques:

1. **Bootstrap sampling:** each tree receives a different sample of training observations.
2. **Random feature selection:** each tree considers a random subset of features when searching for a split.

**Why random features?** If every tree always considers every feature, many trees may become very similar. Random feature selection encourages diversity between trees, and less-correlated trees generally produce a more effective ensemble.

#### 5.1 How Random Forest works
1. Select a bootstrap sample from the training data.
2. Train a decision tree on that sample.
3. At each split, consider a random subset of features.
4. Repeat for many trees.
5. Aggregate their predictions.

**For classification:**
\[
\hat{y} = \operatorname{mode}(T_1(x), T_2(x), ..., T_n(x))
\]

**For probability estimation:**
\[
P(y=1 \mid x) = \frac{1}{n} \sum_{i=1}^{n} P_i(y=1 \mid x)
\]

Where \(n\) is the number of trees.

#### 5.2 Important hyperparameters
| Hyperparameter | Purpose |
|---|---|
| `n_estimators` | Number of trees |
| `max_depth` | Maximum depth of each tree |
| `min_samples_split` | Minimum observations needed to split a node |
| `min_samples_leaf` | Minimum observations required in a leaf |
| `max_features` | Features considered at each split |
| `bootstrap` | Whether bootstrap sampling is enabled |
| `class_weight` | Adjusts class importance |
| `n_jobs` | Number of parallel CPU workers |
| `random_state` | Makes results reproducible |

**Example:**
```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
)
```

**Important trade-offs:**
- More trees can improve stability but increase training/inference costs.
- Deeper trees can capture complex relationships but may overfit.
- Larger minimum leaf sizes constrain model complexity.
- `max_features="sqrt"` is a common classification default.
- `n_jobs=-1` allows scikit-learn to use available CPU cores.

#### 5.3 Out-of-bag (OOB) evaluation
Bootstrap sampling creates an interesting opportunity: for each tree, some training observations are not selected. These are called **out-of-bag (OOB)** observations for that tree.

With a bootstrap sample of size \(n\), the probability a particular observation is never selected is approximately:
\[
\left(1 - \frac{1}{n}\right)^n \approx e^{-1} \approx 0.368
\]

Therefore, approximately 36.8% of unique observations are left out of each tree's bootstrap sample.

Random Forest can use these excluded observations to estimate its out-of-bag score:
```python
RandomForestClassifier(
    n_estimators=200,
    bootstrap=True,
    oob_score=True,
    random_state=42,
)
```

OOB evaluation provides an internal estimate of generalization performance without creating a separate validation split. However, it does not replace the final held-out test set.

### 6. Gradient Boosting
Random Forest is a **bagging** algorithm. Gradient Boosting is a **boosting** algorithm.

The core idea is to build an additive model in stages:
- Model 1 makes initial predictions.
- Model 2 learns to improve the current predictions.
- Model 3 improves the updated predictions.
- The process continues until a stopping condition is reached.

Conceptually:
\[
F_m(x) = F_{m-1}(x) + \eta h_m(x)
\]

Where:
- \(F_m(x)\): updated ensemble prediction.
- \(F_{m-1}(x)\): previous ensemble prediction.
- \(h_m(x)\): new weak learner.
- \(\eta\): learning rate. A smaller learning rate generally requires more boosting iterations.

**Popular boosting implementations:**
| Algorithm | Main characteristics |
|---|---|
| Gradient Boosting | Sequential additive trees |
| XGBoost | Regularized, efficient gradient boosting |
| LightGBM | Efficient gradient boosting, especially for large datasets |
| CatBoost | Gradient boosting with strong categorical-feature support |

For now, we will implement Random Forest. We'll study more advanced optimization and model comparisons later.

### 7. Implementation — Random Forest churn classifier
We will keep the same feature set used by our earlier baseline classifiers:

```python
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]
TARGET = "Churn"
```

We will also use the same `random_state=42`, stratification strategy, and missing-value handling as the previous lessons.

#### 7.1 Project structure
```text
customer-churn-ml/
├── src/
│   └── churn_ml/
│       ├── classification/
│       │   ├── train.py
│       │   ├── decision_tree.py
│       │   └── random_forest.py
│       ├── data/
│       └── features/
└── tests/
    └── unit/
        ├── test_classification.py
        ├── test_decision_tree.py
        └── test_random_forest.py
```

#### 7.2 Create `random_forest.py`
File: `src/churn_ml/classification/random_forest.py`

```python
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from churn_ml.features.engineering import create_customer_features

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = (
    ROOT_DIR
    / "data"
    / "interim"
    / "telco_customer_cleaned.csv"
)

FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]
TARGET = "Churn"

Run:
uv run python -m churn_ml.classification.random_forest
```

#### 7.3 Understand the implementation
- **n_estimators=200:** We train 200 trees. A reasonable starting point; you can later test 100, 200, and 500 trees to measure performance and computational cost.
- **max_depth=10:** Constrains tree depth to reduce overfitting and keep the model manageable.
- **min_samples_leaf=5:** Prevents leaves from representing very small groups of customers.
- **oob_score=True:** Obtains an additional generalization estimate using out-of-bag observations.
- **No class_weight="balanced" yet:** We want an initial baseline without changing the class weighting policy. Test balanced weighting as a separate experiment later.
- **No scaling:** Random Forest uses tree-based splits; feature scaling is generally unnecessary.
- **dropna:** Consistent with earlier baseline demonstrations, not the final production approach. Replace with a proper preprocessing pipeline in Day 30.

### 8. Unit tests
Create: `tests/unit/test_random_forest.py`

Verify:
- The model trains successfully.
- Predictions contain valid classes.
- Predicted probabilities are between 0 and 1.
- Feature importances sum to approximately 1.
- The model uses the expected number of trees.
- OOB score is available and finite.

```python
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


@pytest.fixture
def sample_data():
    X = pd.DataFrame(
        {
            "tenure": [
                1,
                2,
                5,
                8,
                12,
                15,
                20,
                24,
                30,
                36,
                40,
                48,
                50,
                55,
                60,
                65,
            ],
            "MonthlyCharges": [
                80,
                90,
                75,
                85,
                70,
                65,
                60,
                55,
                50,
                45,
                40,
                35,
                30,
                25,
                20,
                15,
            ],
            "service_count": [
                1,
                1,
                2,
                2,
                3,
                3,
                4,
                4,
                5,
                5,
                6,
                6,
                7,
                7,
                8,
                8,
            ],
        }
    )
    y = pd.Series(
        [
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    )
    return X, y


def test_random_forest_training(sample_data):
    X, y = sample_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42, oob_score=True
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Check predictions are valid classes
    assert set(predictions.unique()).issubset({0, 1})
    # Check probabilities are in [0, 1]
    assert all(0 <= p <= 1 for p in probabilities)
    # Check feature importances sum to ~1
    total_importance = model.feature_importances_.sum()
    assert abs(total_importance - 1.0) < 0.01
    # Check OOB score is finite
    assert np.isfinite(model.oob_score_)
```

**Run:**
```bash
uv run pytest tests/unit/test_random_forest.py
uv run pytest
uv run ruff check .
uv run ruff format .
```

The small synthetic dataset is only for unit tests. The full churn dataset is used for model training.

### 9. Compare the three classification models
We now have three classification algorithms:

| Model | Approach | Main strength | Main limitation |
|---|---|---|---|
| Logistic Regression | Linear model | Interpretable baseline | Limited nonlinear relationships |
| Decision Tree | Single tree | Easy-to-understand rules | High variance |
| Random Forest | Bagging of trees | More stable predictions | Less interpretable and more expensive |

After running the three models, record their results:

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---|---|---|
| Training accuracy | Your result | Your result | Your result |
| Test accuracy | Your result | Your result | Your result |
| Precision | Your result | Your result | Your result |
| Recall | Your result | Your result | Your result |
| F1-score | Your result | Your result | Your result |

**Do not assume Random Forest will always win.** The result depends on the dataset, features, hyperparameters, and evaluation method.

Also compare training and test performance:
- **High training and low test performance:** possible overfitting.
- **Similar training and test performance:** potentially better generalization.
- **Low performance on both:** possible underfitting or weak features.

**Important:** We have not yet completed a systematic model-selection process. Day 27 and Day 28 will introduce more comprehensive evaluation metrics.

### 10. Feature importance
Random Forest provides feature importance:
```python
model.feature_importances_
```

**Example interpretation:**
```text
Feature	Importance
tenure	0.50
MonthlyCharges	0.30
service_count	0.20
```

These numbers are illustrative, not actual results.

**Feature importance limitations:**
- It does not prove causation.
- Correlated features can distort importance.
- Impurity-based importance can favor certain types of features.

Later, we will study permutation importance and SHAP for more reliable model interpretation.

### 11. Architecture
![Random Forest architecture diagram](placeholder-for-diagram)

```mermaid
graph LR
    Raw Customer Dataset --> Data Cleaning --> Feature Engineering --> Train / Test Split --> Training Data --> Bootstrap Sampling --> Decision Tree 1 --> Prediction Aggregation --> Random Forest Model --> Evaluation Metrics --> Model Analysis
    Training Data --> Bootstrap Sampling --> Decision Tree 2 --> Prediction Aggregation
    Training Data --> Bootstrap Sampling --> Decision Tree N --> Prediction Aggregation
```

### 12. Practical exercises
Complete these exercises before moving to Day 25.

**Exercise 1 — Number of trees**
Train three models: `n_estimators=50`, `n_estimators=100`, `n_estimators=300`. Compare training time, test accuracy, F1-score, and OOB score. Does increasing the number of trees always improve performance?

**Exercise 2 — Tree depth**
Test: `max_depth=3`, `max_depth=5`, `max_depth=10`, `max_depth=None`. Observe the difference between training and test performance.

**Exercise 3 — Class imbalance**
Compare: `class_weight=None` and `class_weight="balanced"`. Observe what happens to churn precision and recall.

**Exercise 4 — Business interpretation**
Suppose your model predicts a customer has a 75% probability of churning. Should the telecom company automatically offer a discount? Explain why a prediction is not the same as a business decision.

### 13. Knowledge check
**Day 24 assessment**
0/5 answered

1. What is the main objective of bagging?
   - Reduce variance by combining independently trained models
   - Train models sequentially to correct errors
   - Remove all correlated features

2. What makes Random Forest different from a collection of ordinary decision trees?
   - It always uses linear regression
   - It uses bootstrap sampling and random feature subsets
   - It trains only one tree

3. Approximately what proportion of observations are OOB for an individual bootstrap-trained tree?
   - 10%
   - 25%
   - 36.8%

4. How does boosting differ from bagging?
   - Boosting trains learners sequentially to improve the ensemble
   - Boosting always trains all learners independently
   - Boosting does not use training data

5. Does Random Forest generally require StandardScaler?
   - Yes, always
   - No, tree split decisions generally do not require feature scaling
   - Only when there are more than 100 trees

Check answers

### 14. Day 24 completion checklist
- [ ] Understand ensemble learning
- [ ] Explain bagging and boosting
- [ ] Understand bootstrap sampling
- [ ] Explain Random Forest prediction aggregation
- [ ] Understand OOB evaluation
- [ ] Implement random_forest.py
- [ ] Write Random Forest unit tests
- [ ] Compare Logistic Regression, Decision Tree, and Random Forest
- [ ] Complete practical exercises
- [ ] Complete knowledge check

---

## Day 25 — Unsupervised Learning

**Core idea:** Discover natural customer groups without using predefined labels.

### Learning objectives
By the end of this lesson, you should be able to:
1. Explain supervised vs. unsupervised learning.
2. Understand clustering and customer segmentation.
3. Explain distance metrics and why feature scaling matters.
4. Understand K-Means and its mathematical objective.
5. Select a suitable number of clusters using the elbow method.
6. Evaluate clusters using silhouette score.
7. Implement a K-Means segmentation model.
8. Interpret clusters in a business context.

### Supervised vs. unsupervised learning
| | Supervised learning | Unsupervised learning |
|---|---|---|
| Uses labeled data | Uses unlabeled data |
| Has a target variable | No target variable required |
| Predicts known outcomes | Discovers hidden structure |
| Classification, regression | Clustering, dimensionality reduction |

**Examples of unsupervised learning:**
- Customer segmentation
- Fraud pattern discovery
- Product grouping
- Document clustering
- Anomaly detection
- Recommendation-system representations

### What problem are we solving?
Imagine a telecom company has 7,000 customers. The company wants to understand its customer base better:
- Which customers are new?
- Which customers use many services?
- Which customers pay high monthly charges?
- Which customers have long-term relationships?
- Which customer groups might need different marketing strategies?

We don't have predefined customer group labels. Instead of asking a model to predict an existing category, we ask it to discover groups based on similarities in customer characteristics. This is called **unsupervised learning**.

```text
Customer data without group labels → Clustering algorithm → Discover customer segments
```

### What is clustering?
Clustering is the process of grouping observations based on similarity. For customer segmentation, we want customers with similar characteristics to belong to the same group.

Example:
```text
Customer	Tenure	Monthly charges	Services
A	2	85	1
B	4	90	1
C	48	45	6
D	55	40	7
```

A clustering algorithm may discover:
- **Cluster 1:** new customers with relatively high monthly charges.
- **Cluster 2:** long-term customers using more services.

These are illustrative group interpretations, not guaranteed results.

**Important:** A cluster is a mathematical grouping, not automatically a meaningful business segment. We must interpret and validate the groups.

### Distance metrics
Clustering algorithms often use distance to measure similarity. Two customers are considered more similar when their feature vectors are closer according to the selected distance metric.

#### 5.1 Euclidean distance
K-Means commonly uses Euclidean distance.

For two customers represented by two features:
\[
A=(x_1,y_1),\quad B=(x_2,y_2)
\]

Their Euclidean distance is:
\[
d(A,B)=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

**Example:**
```text
Customer A: tenure = 10, MonthlyCharges = 50
Customer B: tenure = 15, MonthlyCharges = 60

Distance:
d=\sqrt{(15-10)^2+(60-50)^2}
d=\sqrt{25+100}=\sqrt{125}\approx11.18
```

The result measures geometric distance in the feature space.

#### 5.2 Why feature scaling matters
Consider these features:
```text
Feature	Typical range
Tenure	0–72 months
MonthlyCharges	18–120
Service count	0–8
```

Monthly charges and tenure have much larger numerical ranges than service count. Distance calculations can therefore be dominated by the larger-scale features. For example, a difference of 20 in monthly charges may outweigh a difference of 1 in service count. This can distort clustering.

**Solution: Standardization**

We can use StandardScaler:
\[
z=\frac{x-\mu}{\sigma}
\]

Where:
- \(x\): original feature value.
- \(\mu\): training feature mean.
- \(\sigma\): training feature standard deviation.
- \(z\): standardized feature.

After standardization, features are expressed in units of standard deviations from their means.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

For an evaluation workflow, fit the scaler on the data used to develop the clustering model, then use that fitted scaler to transform new observations. Do not refit it separately on every incoming customer.

### K-Means clustering
K-Means is a clustering algorithm that partitions observations into \(K\) clusters. Each cluster has a centroid representing its center. The algorithm attempts to minimize the sum of squared distances between observations and their assigned cluster centroids.

#### 6.1 How K-Means works
Suppose we want to segment customers into three groups.

```python
n_clusters = 3
```

The algorithm follows these steps:
1. Initialize three centroids.
2. Calculate each customer's distance to each centroid.
3. Assign each customer to the nearest centroid.
4. Recalculate each centroid as the mean of its assigned customers.
5. Repeat assignment and centroid updates.
6. Stop when the algorithm converges or reaches its iteration limit.

#### 6.2 Mathematical objective
The K-Means objective is called within-cluster sum of squares (WCSS), also known as inertia in scikit-learn.
\[
J=\sum_{k=1}^{K}\sum_{x_i\in C_k} \|x_i-\mu_k\|^2
\]

Where:
- \(K\): number of clusters.
- \(C_k\): observations assigned to cluster \(k\).
- \(x_i\): an observation.
- \(\mu_k\): centroid of cluster \(k\).

K-Means tries to minimize this objective.

#### 6.3 Important hyperparameters
| Parameter | Purpose |
|---|---|
| `n_clusters` | Number of clusters |
| `init` | Centroid initialization method |
| `n_init` | Number of initialization runs |
| `max_iter` | Maximum iterations per run |
| `tol` | Convergence tolerance |
| `random_state` | Reproducibility |

A common configuration:
```python
KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=42,
)
```

k-means++ initializes centroids to help spread them apart and generally improves initialization quality. n_init=10 means the algorithm runs ten initializations and keeps the solution with the lowest inertia.

### How do we choose K?
This is one of the most important decisions in K-Means. We need to decide how many customer groups to create. There is no universal correct number.

Two useful techniques are the elbow method and silhouette score.

#### 7.1 Elbow method
We train K-Means using different values of K and record the inertia.

```text
K	Inertia
1	10,000
2	6,000
3	4,000
4	3,200
5	2,800
6	2,550
7	2,400
```

These are illustrative values.

Inertia decreases as the number of clusters increases. Look for a point where additional clusters produce diminishing returns.

```text
2K4K6K8K10K1234567
```

We look for the elbow: a point where adding another cluster provides progressively smaller reductions in inertia. But the elbow is a heuristic, not a guaranteed optimal solution.

#### 7.2 Silhouette score
Silhouette score measures how well an observation fits its own cluster compared with neighboring clusters.

For an observation:
\[
s=\frac{b-a}{\max(a,b)}
\]

Where:
- \(a\): average distance to observations in its own cluster.
- \(b\): lowest average distance to observations in another cluster.

**Interpretation:**
```text
Score	Interpretation
Close to +1	Well-separated cluster assignment
Around 0	Near a cluster boundary
Negative	Possibly assigned to the wrong cluster
```

The overall score is the average across observations. A higher silhouette score generally indicates better-separated, more cohesive clusters. However, a high score does not automatically mean the segments are commercially useful.

### Implementation — Customer segmentation
Now we'll build a clustering model using the same telecom dataset.

Our objective is to discover customer groups based on three numerical features:
```python
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]
```

Notice that we will not use Churn as a clustering feature. We want to discover customer segments independently of the known churn outcome. We can examine churn rates by segment afterward to understand whether certain segments have different churn patterns.

#### 8.1 Project structure
```text
customer-churn-ml/
├── data/
│   ├── interim/
│   │   └── telco_customer_cleaned.csv
│   └── processed/
│       └── customer_segments.csv
├── src/
│   └── churn_ml/
│       └── clustering/
│           ├── __init__.py
│           └── kmeans.py
└── tests/
    └── unit/
        └── test_kmeans.py
```

Create the directory if it doesn't exist:
```bash
mkdir -p src/churn_ml/clustering
```

#### 8.2 Implement K-Means
Create: `src/churn_ml/clustering/kmeans.py`

```python
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from churn_ml.features.engineering import create_customer_features

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT_DIR / "data" / "interim" / "telco_customer_cleaned.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "customer_segments.csv"
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "service_count",
]


def load_customer_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df
```

Run:
```bash
uv run python -m churn_ml.clustering.kmeans
```

#### 8.3 Understand the implementation
Step 1 — Load and prepare data: We reuse existing feature engineering logic, excluding missing values in the three clustering features for this first baseline.

Step 2 — Standardize features: We use StandardScaler because K-Means relies on distances.

Step 3 — Evaluate cluster counts: We train models for K values from 2 to 8 and calculate inertia and silhouette score. This gives us evidence to help choose a useful K.

Step 4 — Train the selected model: We initially use three clusters: `n_clusters=3`. This is a starting experiment, not a claim that three is the best number.

Step 5 — Analyze customer profiles: We calculate average values in the original units. This is important: standardized centroids are useful internally, but business stakeholders need understandable values such as average tenure in months and monthly charges in dollars.

Step 6 — Analyze churn after clustering: We calculate churn rate by segment only after the groups have been created. This helps answer: "Do some customer segments have higher churn rates than others?" It does not mean the clustering model was trained to predict churn.

### Unit tests
Create: `tests/unit/test_kmeans.py`

```python
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from churn_ml.clustering.kmeans import evaluate_cluster_counts


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "tenure": [
                1,
                2,
                3,
                4,
                5,
                40,
                42,
                45,
                48,
                50,
                65,
                67,
                68,
                70,
                72,
            ],
            "MonthlyCharges": [
                90,
                85,
                95,
                88,
                92,
                50,
                55,
                48,
                52,
                45,
                25,
                30,
                20,
                28,
                22,
            ],
            "service_count": [
                1,
                1,
                2,
                1,
                2,
                4,
                5,
                4,
                5,
                4,
                7,
                8,
                7,
                8,
                7,
            ],
        }
    )


def test_kmeans_creates_expected_number_of_clusters(sample_data):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sample_data)
    model = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
    model.fit(X_scaled)
    labels = model.labels_
    assert len(labels) == len(sample_data)
    assert len(set(labels)) <= 3
```

Run:
```bash
uv run pytest tests/unit/test_kmeans.py
uv run pytest
uv run ruff check .
uv run ruff format .
```

The last test checks the parameter validation before loading the actual dataset.

### Interpreting customer segments
After training, inspect:
```python
print(result["profiles"])
print(result["segment_sizes"])
print(result["churn_rate_by_segment"])
```

Imagine the results look like this:
```text
Segment	Average tenure	Monthly charges	Services	Possible interpretation
0	5 months	$85	2	New, higher-charge customers
1	45 months	$55	5	Established, multi-service customers
2	65 months	$30	7	Long-term, lower-charge customers
```

These are hypothetical values for learning. The business can use these insights to investigate different retention strategies.

For example:
- **Segment 0:** onboarding and early customer engagement.
- **Segment 1:** loyalty benefits and service bundles.
- **Segment 2:** retention and satisfaction monitoring.

Do not assign names to segments based only on their numeric IDs. Cluster 0 does not inherently mean "new customers." The labels are arbitrary and can change between model runs. Also, validate the stability and commercial relevance of these groups before deploying a segmentation strategy.

### Limitations of K-Means
K-Means is useful, but it has important limitations.

| Limitation | Explanation | Possible solution |
|---|---|---|
| Must choose K | Number of clusters must be specified | Elbow and silhouette analysis |
| Sensitive to scale | Large numerical ranges dominate distances | StandardScaler |
| Sensitive to outliers | Extreme values can move centroids | Investigate outliers; consider robust alternatives |
| Assumes roughly spherical clusters | Distance-to-centroid grouping works best for compact groups | Try DBSCAN or hierarchical clustering |
| Numerical features | Standard K-Means requires numerical input | Encode categorical features carefully or use another clustering method |
| Initialization sensitivity | Different initial centroids can produce different results | k-means++ and multiple initializations |

One important distinction: K-Means is not a universal customer segmentation solution. Its assumptions should fit the structure of the data.

### Production architecture
Our current implementation is an experiment. A production clustering service needs to persist both the fitted scaler and the fitted K-Means model.

```mermaid
graph LR
    Customer Data Source --> Data Validation --> Feature Engineering --> Feature Scaling --> K-Means Clustering --> Customer Segment Assignment --> Segment Profile Analysis --> Business Strategy
    --> Persist Fitted Scaler --> Persist Clustering Model --> New Customer Apply Same Feature Engineering --> Load Fitted Scaler --> Load Fitted K-Means Model --> Predict Customer Segment
```

For production, also consider:
- Versioning the model and scaler together.
- Monitoring segment sizes and feature distributions.
- Detecting changes in customer behavior.
- Retraining when the customer population changes significantly.
- Validating that new customers can be assigned reliably.
- Tracking the business outcomes of segment-specific strategies.

A key technical point: K-Means does not provide a native predict_proba method. It assigns a new customer to the nearest learned centroid.

### Practical exercises
Complete these experiments using the telecom dataset.

**Exercise 1 — Find a suitable K**
Test: `n_clusters = 2`, `n_clusters = 3`, `n_clusters = 4`, `n_clusters = 5`, `n_clusters = 6`. Record: inertia, silhouette score, number of customers in each segment. Explain which K you would choose and why.

**Exercise 2 — Feature scaling**
Train two clustering models: One using original numerical features, one using standardized numerical features. Compare the segment assignments and cluster profiles. Explain why the results differ.

**Exercise 3 — Customer profiling**
For each segment, calculate: average tenure, average monthly charges, average service count, number of customers, churn rate. Write a short business interpretation of each segment.

**Exercise 4 — Business decision**
Suppose one segment has a churn rate of 40%, while another has a churn rate of 10%.
1. What might explain the difference?
2. What additional data would you investigate?
3. Would you automatically offer discounts to the first segment? Why or why not?

### Knowledge check
**Day 25 assessment**
0/5 answered

1. Does unsupervised learning require a target variable?
   - Yes, always
   - No, it discovers structure without predefined target labels
   - Only for K-Means

2. Why do we standardize features before K-Means?
   - To make the dataset larger
   - To make all features categorical
   - To prevent large-scale features from dominating distance calculations

3. What does a K-Means centroid represent?
   - The mean position of observations assigned to a cluster
   - The customer with the highest charges
   - The churn rate of a segment

4. What does inertia measure?
   - The number of customers who churn
   - The sum of squared distances to assigned centroids
   - The accuracy of churn predictions

5. What is the silhouette score used for?
   - Measuring cluster cohesion and separation
   - Predicting customer lifetime value
   - Measuring model training speed

Check answers

### Day 25 completion checklist
- [ ] Understand supervised vs. unsupervised learning
- [ ] Understand clustering and customer segmentation
- [ ] Understand Euclidean distance
- [ ] Explain why feature scaling matters
- [ ] Understand K-Means and centroids
- [ ] Implement the K-Means model
- [ ] Evaluate K using inertia and silhouette score
- [ ] Analyze customer profiles
- [ ] Calculate churn rate by segment after clustering
- [ ] Complete practical exercises and knowledge check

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
13. **Ensemble methods improve stability:** Random Forest (bagging) combines bootstrap samples and random feature subsets; Gradient Boosting (boosting) trains sequentially to reduce bias.
14. **Tree-based models generally do not require feature scaling** since split decisions depend on feature ordering, not magnitude.
15. **OOB evaluation provides an internal generalization estimate** without needing a separate validation split, but does not replace the held-out test set.
16. **Unsupervised learning discovers structure from unlabeled data**; K-Means groups customers by numerical similarity, but requires feature scaling and a chosen K via the elbow method or silhouette score.
17. **Cluster interpretations must be validated business-side** — mathematical groupings are not automatically meaningful segments, and results depend on feature selection, scaling, and K choice.
18. **Production clustering services must persist both the fitted scaler and the fitted model** to reliably assign new customers to segments.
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
13. **Ensemble methods improve stability:** Random Forest (bagging) combines bootstrap samples and random feature subsets; Gradient Boosting (boosting) trains sequentially to reduce bias.
14. **Tree-based models generally do not require feature scaling** since split decisions depend on feature ordering, not magnitude.
15. **OOB evaluation provides an internal generalization estimate** without needing a separate validation split, but does not replace the held-out test set.
