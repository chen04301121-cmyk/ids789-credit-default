
# IDS 789 — Credit Card Default Prediction

Predict whether a credit card client defaults next month using the UCI *Default of Credit Card Clients* dataset (Taiwan, 2005; 30,000 original clients).

This project compares Logistic Regression, Random Forest, and XGBoost, and examines credit default risk through exploratory data analysis, model evaluation, interpretability, calibration, fairness, and business risk trade-offs.

Capital One serves as the business case framing. The models are trained on public UCI data, not Capital One's proprietary customer data.

## Results at a glance

Held-out test set: 4,495 clients.

| Model | ROC-AUC (95% CI) | PR-AUC | Brier Score |
|---|---|---|---|
| Logistic Regression | 0.749 (0.729–0.767) | 0.517 | 0.141 |
| Random Forest | 0.773 (0.755–0.790) | 0.555 | 0.136 |
| XGBoost | **0.776** (0.759–0.794) | **0.560** | **0.135** |

Both tree-based models outperform Logistic Regression on the held-out test set. XGBoost has the highest observed ROC-AUC and PR-AUC and the lowest Brier score. However, its advantage over Random Forest is small, and the bootstrap confidence interval for the ROC-AUC difference includes zero.

**Recommended approach:** XGBoost trained without the selected sensitive attributes (sex, age, and marital status), with the decision threshold determined by business cost assumptions rather than using 0.5 automatically.

Removing sensitive attributes does not guarantee fairness, and the business costs considered are illustrative rather than actual Capital One financial estimates.

Full evaluation and trade-offs are documented in:

- `notebooks/04_model_comparison.ipynb`
- `reports/04_model_comparison.html`

## Project workflow

The project consists of four technical phases:

1. **Data Preparation:** Audit and clean the raw UCI data, engineer behavioral features, and create reproducible training, validation, and test datasets.
2. **Model Training:** Train and tune Logistic Regression, Random Forest, and XGBoost using validation ROC-AUC.
3. **Model Comparison:** Evaluate test performance, classification thresholds, calibration, interpretability, fairness, and risk trade-offs.
4. **Data Analysis:** Extend the exploratory analysis, investigate default-risk patterns, connect EDA with model importance, and interpret the findings in a consumer credit risk management context.

The technical findings support the team's final report and presentation.

## Repository layout

```text
data/
  raw/
    UCI_Credit_Card.csv               Original UCI dataset
  processed/
    README.md                         Data dictionary and split documentation
    train.csv                         Training dataset
    val.csv                           Validation dataset
    test.csv                          Held-out test dataset

src/
  prepare_data.py                     Cleaning, feature engineering,
                                      and stratified train/val/test split

notebooks/
  01_data_quality.ipynb               Data quality audit (Chen Liu)
  02_eda.ipynb                        Initial exploratory data analysis (Chen Liu)
  03_model_training.ipynb             LR, RF, XGBoost training (Andy Zhou)
  04_model_comparison.ipynb           Model evaluation and comparison (Yunzhou Wang)
  05_data_analysis.ipynb              Extended credit risk analysis (Chen Liu)

models/
  lr.joblib                           Trained Logistic Regression
  rf.joblib                           Trained Random Forest
  xgb.joblib                          Trained XGBoost
  xgb_no_sensitive.joblib             XGBoost without selected sensitive attributes
  training_config.json                Model settings and environment details

outputs/
  validation_metrics.csv              Validation model metrics
  test_metrics.csv                    Held-out test metrics
  val_predictions.csv                 Validation predictions
  test_predictions.csv                Test predictions
  recommended_model_predictions.csv   Recommended model predictions
  data_analysis/                      Descriptive summaries, risk-factor tables,
                                      model alignment and segment analysis

figures/
  fig1_class_balance.png              Default class distribution
  fig2_default_by_pay1.png            Default by repayment status
  fig3_default_by_limit.png           Default by credit limit
  fig4_default_by_utilization.png     Default by credit utilization
  fig5_default_by_age.png             Default by age
  model_training/                     Training and validation figures
  model_comparison/                   Evaluation, SHAP and fairness figures
  data_analysis/                      Extended analysis figures (Figures 6–10)

reports/
  04_model_comparison.html            Rendered model comparison results
  05_data_analysis.md                 Report-ready Data Analysis section
  05_data_analysis_summary.md         Data Analysis handoff summary

run_all.py                             Reproducibility pipeline
requirements.txt                       Pinned Python dependencies
environment.yml                        Conda environment configuration
```

## Team contributions

| Member | Responsibility | Main deliverables |
|---|---|---|
| Chen Liu | Data Preparation and Data Analysis | Data cleaning, feature engineering, EDA, extended risk analysis, report-ready findings |
| Andy Zhou | Model Training | Logistic Regression, Random Forest, XGBoost, hyperparameter tuning, saved models and predictions |
| Yunzhou Wang (David) | Model Comparison | Model evaluation, threshold analysis, calibration, SHAP, fairness analysis, model recommendation |
| Yihan Wang | Final Report Integration | Final report synthesis, technical interpretation, references, and overall report consistency |

The final presentation is a team deliverable.

## Reproduce

### Requirements

- Python 3.12
- Dependencies listed in `requirements.txt`
- A local Python environment compatible with the pinned package versions

The versions of scikit-learn and XGBoost should match the training environment when loading the saved model files.

### Option A — Conda

```bash
conda env create -f environment.yml
conda activate ids789
python run_all.py
```

### Option B — Python virtual environment

Create a virtual environment:

```bash
python3.12 -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete pipeline:

```bash
python run_all.py
```

### Pipeline execution order

`run_all.py` executes the project in the following order:

| Step | Script or notebook | Purpose |
|---|---|---|
| 1 | `src/prepare_data.py` | Prepare datasets |
| 2 | `notebooks/01_data_quality.ipynb` | Audit data quality |
| 3 | `notebooks/02_eda.ipynb` | Initial exploratory analysis |
| 4 | `notebooks/03_model_training.ipynb` | Train and validate models |
| 5 | `notebooks/04_model_comparison.ipynb` | Compare and evaluate models |
| 6 | `notebooks/05_data_analysis.ipynb` | Extended data and credit risk analysis |

All notebooks are executed in place, and their results are saved to the corresponding output directories.

To reproduce the entire project:

```bash
python run_all.py
```

To rerun only the extended Data Analysis without retraining models:

```bash
python run_all.py --from 6
```

This requires the previously generated datasets, model predictions, and model comparison outputs to be available.

To rerun Model Comparison and Data Analysis:

```bash
python run_all.py --from 5
```

To work interactively:

```bash
python -m jupyter lab
```

Open the notebooks in numerical order.

The project uses `random_state = 42` for reproducibility. A complete execution should be checked against the committed results, allowing for small numerical differences across compatible environments.

## Data and modeling methodology

### Dataset

The UCI *Default of Credit Card Clients* dataset contains 30,000 original records from a Taiwanese credit card issuer in 2005.

As a preprocessing decision, 35 records with identical values across all non-ID columns were removed, leaving 29,965 observations for analysis. Because distinct clients may share identical observed characteristics, this deduplication rule is treated as a modeling assumption rather than a confirmed identification of duplicate clients.

The target variable, `default`, indicates whether the client defaults on the payment due in the following month.

The dataset is divided using a stratified 70/15/15 split:

| Dataset | Observations |
|---|---:|
| Training | 20,975 |
| Validation | 4,495 |
| Test | 4,495 |
| Total | 29,965 |

The split preserves approximately the same default rate across all three datasets.

### Feature engineering

The preprocessing pipeline constructs behavioral features, including:

- `UTIL_1`: Most recent credit utilization.
- `UTIL_AVG`: Average utilization over six months.
- `N_MONTHS_DELAYED`: Number of months with a repayment delay.
- `MAX_DELAY`: Maximum recorded repayment delay.

All model inputs use information from April–September 2005 to predict the subsequent October default outcome.

`ID` is a row identifier and `default` is the target. Neither is used as a predictive feature.

### Model selection and evaluation

Three models are trained:

- Logistic Regression
- Random Forest
- XGBoost

Hyperparameters are selected using validation ROC-AUC.

The held-out test set is reserved for final evaluation rather than hyperparameter tuning or threshold selection.

The comparison includes ROC-AUC, PR-AUC, classification thresholds, confusion matrices, calibration, SHAP, permutation importance, fairness analysis, and illustrative risk costs.

## Data Analysis and Credit Risk Insights

The extended Data Analysis builds on the initial EDA and examines how borrower characteristics relate to default risk and model predictions.

### Main findings

**1. Repayment history is the dominant default-risk signal.**

Clients with no repayment delay during the six-month observation period have an observed default rate of approximately 11.7%, compared with approximately 70.3% for clients late in all six months.

The three major repayment-delay features account for approximately 43.3% of total mean absolute SHAP importance in the full-feature XGBoost model.

**2. Payment behavior contains additional predictive information.**

Clients who paid nothing on a positive bill have an observed default rate of approximately 52.5%, compared with 13.9% among those who paid in full.

**3. Credit limit and utilization show meaningful but non-causal relationships with default risk.**

Higher credit limits are associated with lower observed default rates, while utilization exhibits nonlinear patterns.

**4. Descriptive analysis helps explain model behavior.**

The strongest EDA patterns broadly agree with SHAP and permutation importance, particularly for repayment history.

Nonlinear relationships are consistent with the stronger observed predictive performance of Random Forest and XGBoost compared with Logistic Regression.

**5. Predicting first-time defaults remains challenging.**

Among defaulters in the held-out test set, approximately 36.6% had no recorded repayment delays in the preceding six months.

The recommended model identifies only approximately 27.5% of those clients at the selected cost-based threshold.

### Detailed analysis

The complete report-ready analysis is available in:

- `reports/05_data_analysis.md`

A concise integration guide is available in:

- `reports/05_data_analysis_summary.md`

Reproducible calculations, supporting data, and figures are provided in:

- `notebooks/05_data_analysis.ipynb`
- `outputs/data_analysis/`
- `figures/data_analysis/`

## Capital One business context and limitations

Capital One is used as the business case to discuss potential applications of credit risk modeling, including:

- Automated underwriting and borrower risk assessment.
- Credit loss forecasting.
- Credit line management and collection monitoring.
- Model governance, validation, interpretability, and fairness.

The models in this project were not developed using Capital One customer data and are not deployed by Capital One.

Important limitations include:

- The dataset describes one Taiwanese credit card issuer in 2005.
- The sample may not represent modern US lending populations.
- Some repayment-status codes are undocumented or inconsistently represented across months.
- The dataset lacks certain borrower, exposure, and loss-severity information.
- Associations and model importance do not establish causality.
- Removing sensitive attributes does not guarantee fairness.
- The assumed 5:1 false-negative to false-positive cost ratio is illustrative and is not based on Capital One financial records.
- Performance on Capital One's actual customer population has not been evaluated.

The results should therefore be interpreted as evidence from a historical public dataset, not as estimates of Capital One's real lending performance.

## References

Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.

UCI Machine Learning Repository. *Default of Credit Card Clients* (Dataset 350).  
https://archive.ics.uci.edu/dataset/350

Capital One Financial Corporation. (2025). *Form 10-K for the fiscal year ended December 31, 2025*.  
https://www.sec.gov/Archives/edgar/data/927628/000092762826000024/cof-20251231.htm
