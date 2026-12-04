# IDS 789 — Credit Card Default Prediction

Predict whether a credit card client defaults next month, using the UCI *Default of Credit Card Clients* dataset (Taiwan, 2005; 30,000 clients). We compare Logistic Regression, Random Forest and XGBoost, and discuss risk trade-offs, calibration, interpretability and fairness in a lending context (Capital One case framing).

## Results at a glance (held-out test set, 4,495 clients)

| Model | ROC-AUC (95% CI) | PR-AUC | Brier |
|---|---|---|---|
| Logistic Regression | 0.749 (0.729–0.767) | 0.517 | 0.141 |
| Random Forest | 0.773 (0.755–0.790) | 0.555 | 0.136 |
| XGBoost | **0.776** (0.759–0.794) | **0.560** | **0.135** |

Recommendation: **XGBoost without the sensitive attributes** (sex, age, marital status), with the decision threshold set from business costs rather than 0.5. Details, trade-offs and limitations are in `notebooks/04_model_comparison.ipynb` (rendered copy: `reports/04_model_comparison.html`).

## Repository layout

```
data/raw/UCI_Credit_Card.csv        raw data (UCI / Kaggle copy)
data/processed/                     train / val / test splits + data dictionary (README.md)
src/prepare_data.py                 cleaning, feature engineering, stratified 70/15/15 split
notebooks/
  01_data_quality.ipynb             missing values, duplicates, undocumented codes      (Chen Liu)
  02_eda.ipynb                      default-rate patterns, figures/fig1–fig5            (Chen Liu)
  03_model_training.ipynb           LR / RF / XGBoost tuned on validation ROC-AUC       (Yihan Wang)
  04_model_comparison.ipynb         test metrics, thresholds & costs, calibration,
                                    SHAP, fairness, recommendation                      (Yunzhou Wang)
models/                             saved models (*.joblib) + training_config.json
outputs/                            metrics tables and predictions (CSV)
figures/                            EDA, model_training/ and model_comparison/ figures
reports/                            HTML export of the comparison notebook
run_all.py                          rebuilds everything from the raw data, in order
```

## Reproduce

Requires Python 3.12. Package versions are pinned in `requirements.txt` to the ones used to train the saved models; `scikit-learn` and `xgboost` must match for `models/*.joblib` to load.

**Option A — conda**

```bash
conda env create -f environment.yml
conda activate ids789
python run_all.py
```

**Option B — venv**

```bash
python3.12 -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs `src/prepare_data.py` and then executes notebooks 01 → 04 in place (about 3–4 minutes on a laptop). Use `python run_all.py --from 4` to rerun only from a given step. To work interactively instead, run `jupyter lab` from the repo root and open the notebooks in order; they locate `data/`, `models/` and `outputs/` from either the repo root or `notebooks/`.

Everything uses `random_state = 42`. A full rerun reproduces the committed metrics exactly; saved probabilities can differ in the last floating-point digits (~1e-15) across machines.

## Data and scope notes

- `ID` is a row identifier and `default` is the target; neither is used as a feature. The test set is used only in notebook 04, after all tuning and threshold selection were done on validation data.
- Costs in the trade-off analysis (e.g. a missed default costing 5× a false alarm) are illustrative assumptions, not actual Capital One figures.
- The data are from one Taiwanese issuer in 2005. Results describe this dataset and are not claims about real-world lending performance.

Source: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480. Dataset: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/350.
