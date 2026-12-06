# 4. Data Analysis and Credit Risk Insights

*Author: Chen Liu. Calculations: `notebooks/05_data_analysis.ipynb`. Supporting tables: `outputs/data_analysis/`. Figures 1–5: `figures/`; Figures 6–10: `figures/data_analysis/`.*

## 4.1 Data Overview and Analysis Approach

The analysis uses the UCI *Default of Credit Card Clients* dataset (Yeh & Lien, 2009): 30,000 credit card clients of a Taiwanese issuer, with monthly repayment status, bill amounts and payment amounts for April–September 2005. Each client is scored at the end of September 2005, and the target is default on the payment due in October 2005. All model inputs therefore describe the period before the outcome. Strongly predictive repayment history is legitimate history, not leakage.

After 35 duplicate records were removed, the cleaned sample contains 29,965 clients, of whom 6,630 (22.1%) defaulted. The data were split once, stratified by default, into training (20,975), validation (4,495) and test (4,495) sets with the same default rate (22.11%–22.14%). No client appears in more than one set. Model selection and decision thresholds in Parts 2 and 3 used validation data only.

An audit of the preparation steps found no errors requiring correction (`outputs/data_analysis/data_audit_checks.csv`). Two data features are carried forward as limitations. First, repayment codes −2 and 0, which make up 67% of monthly status values, are not defined in the official codebook. Second, the code for a one-month delay appears in 12.3% of September values but in at most 0.09% of earlier months, which suggests inconsistent coding across months.

Default rates are computed within groups of the cleaned sample, with group sizes reported. To connect descriptive patterns with the models, each feature's marginal association (univariate ROC-AUC on the training set) is compared with its XGBoost SHAP share and permutation importance from Part 3. The recommended model's errors are then examined by segment on the test set.

## 4.2 Default Patterns Across Borrower Characteristics

**Class imbalance.** With 22.1% defaults (Figure 1), a model that predicts no defaults would be 77.9% accurate yet useless. This is why the project evaluates ranking and detection metrics rather than accuracy.

**Repayment history is the strongest pattern.** Default rises with the frequency of past delays: from 11.7% among clients never late in six months (n = 19,918) to 29.9% after one late month (n = 4,405) and 70.3% for clients late in all six months (n = 1,340) (Figure 6). It also rises with severity: clients whose worst status was two months late default at 43.6% (n = 7,187), and those at three or more months at 62.8% (n = 1,192). The most recent month is especially informative: 13.8% with no September delay, 34.0% after a one-month delay and 69.5% after two or more months (Figure 2). These measures are highly correlated (Spearman ρ = 0.88 between number of delayed months and worst delay), so they describe one behavior rather than independent risks.

**Payment behavior adds information that bill size does not.** Clients who paid nothing in September on a positive August bill defaulted at 52.5% (n = 2,219), against 13.9% for those who paid in full (n = 6,819) (Figure 8). Across September bill bands, by contrast, default varies only between 20.1% and 24.8%.

**Higher credit limits are associated with lower default.** Default falls from 31.8% for limits ≤ NT$50,000 to 11.2% above NT$500,000 (Figure 3). Part of this reflects repayment: 32.5% of low-limit clients were late in September, against 14.9% of clients with limits above NT$200,000. The gradient persists within repayment groups, however: among clients not late in September, default falls from 19.9% to 10.3% across limit groups (Figure 7). Limits are set by the issuer using information absent from the data, such as income and bureau records. The pattern is therefore best read as the limit carrying prior screening information, not as evidence that higher limits reduce risk.

**Utilization is non-linear.** Default is lowest at 0–25% utilization (about 17%) and highest above 100% (30.1% in September; 34.2% on the six-month average), but it is also elevated for zero or negative balances (24.8% in September; 34.9% for a zero or negative six-month average, n = 1,041) (Figure 4). These values follow from the definition `bill / limit`. Negative bills are credit balances (590 clients), zero bills mean no balance (1,978), and bills above the limit (2,115) can arise from interest, fees or spending above the limit. They are kept as valid observations.

**Demographic differences are modest.** Default is 24.2% for men and 20.8% for women, and 20.4%–26.8% across age groups (Figure 5; the 61+ group has n = 272). These are descriptive differences that may reflect income, limits or product use. They do not support treating applicants differently by sex, age or marital status, which are protected characteristics in US consumer lending (Equal Credit Opportunity Act, Regulation B).

## 4.3 Key Predictors and Model Interpretation

The descriptive patterns largely explain what the trained models rely on (Figure 9; `outputs/data_analysis/eda_model_alignment.csv`).

**Agreement.** The three features with the strongest marginal association are `N_MONTHS_DELAYED` (AUC 0.729), `MAX_DELAY` (0.711) and `PAY_1` (0.690). The same three are the top XGBoost features by SHAP, together accounting for 43.3% of total mean |SHAP|. They are also in the top four by permutation importance for both tree models. Demographic variables are weak in both views: marginal strength ≤ 0.522 and SHAP share ≤ 2.8%. Removing them changes XGBoost test ROC-AUC only from 0.776 to 0.775 (Part 3).

**Differences.** Some variables are strong on their own but receive little model weight because their information overlaps with other inputs. `LIMIT_BAL` has the sixth-strongest marginal association but only 4.2% of SHAP; it is correlated with September status (ρ = −0.30) and utilization (ρ = −0.41). The monthly status columns `PAY_2`–`PAY_6` (AUC 0.59–0.64) each hold under 1% of SHAP, because the engineered summaries capture the same six months. The reverse also occurs. Utilization is weak marginally (AUC 0.55–0.57) because its U-shape cancels out in a single ranking measure, yet it holds about 4.7% of SHAP each for `UTIL_1` and `UTIL_AVG`. `BILL_AMT1` has almost no marginal association (0.518) yet ranks fourth by SHAP (7.6%). This is consistent with a conditional effect, where the same bill carries different risk at different limits and payment levels, but the present analysis cannot isolate the exact interaction. The importance measures themselves also differ. Logistic Regression concentrates its permutation importance on `N_MONTHS_DELAYED` (AUC drop 0.143) and ranks `PAY_1` only twelfth, whereas the tree models spread importance across the delay features.

**Linear vs. non-linear models.** Random Forest and XGBoost outperform Logistic Regression by 0.024 and 0.028 test ROC-AUC, with bootstrap intervals excluding zero. XGBoost and Random Forest differ by only 0.004, and that interval includes zero (Part 3). The EDA shows three patterns that a linear model on these features cannot represent directly: a step change in risk at the first late payment, non-monotone risk among the never-late codes (−2: 13.5%, −1: 14.7%, 0: 10.8% by worst status), and U-shaped utilization and payment patterns. This is a plausible mechanism for the tree models' advantage, not a tested causal explanation.

**Interpretive cautions.** Association, predictive importance and causation are distinct. SHAP and permutation importance describe how a fitted model uses inputs in this sample, and correlated inputs can share or shift importance. A statistically reliable difference (XGBoost vs. Logistic Regression) is not automatically a practically important one. Conversely, a 13.9% vs. 52.5% default rate by payment behavior is large enough to matter for decisions, whether or not it is causal.

**Where the patterns stop working.** Because predictions are driven by repayment history, the recommended model (XGBoost without sensitive attributes, at the validation-chosen cost threshold of 0.17) is weakest for first-time defaults. In the test set, 364 of 995 defaulters (36.6%) were never late in six months, and the model flags only 27.5% of them. Overall, 95.8% of missed defaulters were not late in September, and recall is 43.4% for clients not late in September against 94.0% and 99.7% for clients one and two-plus months late (Figure 10). Predicted and actual default rates agree within about two percentage points in every segment examined except clients aged 51+, whose risk is understated (24.1% predicted vs. 28.4% observed, n = 363).

## 4.4 Implications for Consumer Credit Risk Management

The following are conceptual implications drawn from public data; they are not verified Capital One outcomes, and the models trained here are not used by Capital One. Capital One's 2025 Form 10-K states that the company relies on quantitative models, and in some cases AI, for activities including grading loans, extending credit and pricing products. It also cautions that models based on historical data may not accurately predict future outcomes (Item 1A, Risk Factors).

- **Automated underwriting and risk assessment.** Recent repayment behavior and payment-to-bill ratios carry most of the predictive signal, with credit limit and utilization adding information. Because these features require account history, the results speak mainly to existing-account management rather than to new applicants.
- **Credit loss forecasting.** The models estimate a probability of default only. Expected credit loss additionally requires exposure at default and loss given default, which this dataset does not contain. Capital One's allowance for credit losses estimates expected losses over the contractual life of loans using loss-forecasting models based on historical data plus a qualitative component (2025 Form 10-K, auditor's critical audit matters). A probability-of-default model is one possible input to such a process, not a substitute for it.
- **Credit line and collection management.** Ranking clients by predicted risk concentrates defaults. On the test set, the riskiest 10% of clients include 32.3% of all defaults (default rate 71.3%, 3.2 times the average), and the riskiest 20% include 50.6% (KS = 0.42; `outputs/data_analysis/gains_table_recommended.csv`). Missed payments and non-payment on a positive bill are natural monitoring signals. The weakness on first-time defaults means such signals detect deterioration rather than anticipate it.
- **Model risk management.** Historical data, distribution shift, coding inconsistencies and group-level calibration gaps all argue for independent validation and ongoing monitoring before a comparable model is relied on.

## 4.5 Limitations

- **Data age and geography.** The data describe one Taiwanese issuer in 2005, with six months of history. Products, borrower populations, regulation and economic conditions differ from those of a present-day US lender. Capital One's portfolio has also changed materially, including its acquisition of Discover, completed on 18 May 2025. **This study does not estimate how these models would perform on Capital One's real customer population.**
- **Representativeness and missing information.** The dataset lacks income, bureau data, account status and loss amounts, so several patterns (limit, zero balances) cannot be explained fully.
- **Data coding.** Undocumented repayment codes and the apparent change in delay coding across months add uncertainty to repayment-severity measures.
- **Causal interpretation.** All findings are associations; SHAP and permutation importance are not causal effects.
- **Fairness.** Removing sex, age and marital status does not make a model fair. Group differences remain through correlated features and different base rates (Part 3), and risk for clients aged 51+ is understated by about four percentage points.
- **Illustrative costs.** The 5:1 cost ratio behind the 0.17 threshold is an assumption, not a Capital One figure.

## 4.6 Key Findings

1. **Repayment history dominates default risk.** Default rises from 11.7% for never-late clients to 70.3% for clients late every month, and the three delay features account for 43.3% of XGBoost SHAP importance.
2. **Payment behavior is informative beyond bill size.** Paying nothing on a positive bill is associated with 52.5% default, against 13.9% for paying in full.
3. **Credit limit and utilization reflect screening and non-linear risk.** Both are informative, but the relationships are not causal and partly overlap with repayment history.
4. **The EDA explains the models.** Strong repayment gradients match the top features, correlated and U-shaped variables explain the ranking differences, and non-linear patterns are consistent with the tree models' 0.024–0.028 AUC advantage over Logistic Regression.
5. **First-time defaults are the main blind spot.** 36.6% of test defaulters were never late, and the recommended model flags only 27.5% of them.

### Figures for this section

| Figure | File | Caption |
|---|---|---|
| 1 | `figures/fig1_class_balance.png` | Class balance: 6,630 of 29,965 clients (22.1%) default. |
| 2 | `figures/fig2_default_by_pay1.png` | Default rate by September repayment status, with group sizes. |
| 3 | `figures/fig3_default_by_limit.png` | Default rate by credit limit (NT$). |
| 4 | `figures/fig4_default_by_utilization.png` | Default rate by September utilization (bill / limit). |
| 5 | `figures/fig5_default_by_age.png` | Default rate by age group (descriptive only). |
| 6 | `figures/data_analysis/fig6_default_by_delay_history.png` | Default rate by number of delayed months and by worst repayment status, April–September 2005. |
| 7 | `figures/data_analysis/fig7_limit_within_repayment_status.png` | Default rate by credit limit within September repayment groups. |
| 8 | `figures/data_analysis/fig8_default_by_payment_ratio.png` | Default rate by September payment as a share of the August bill. |
| 9 | `figures/data_analysis/fig9_eda_vs_model_importance.png` | Marginal association (training set) vs. XGBoost SHAP share for the main features. |
| 10 | `figures/data_analysis/fig10_recall_by_repayment_status.png` | Recommended model: recall by September repayment status, test set, threshold 0.17. |

### References

- Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
- UCI Machine Learning Repository. Default of Credit Card Clients (Dataset 350). https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Capital One Financial Corporation. Form 10-K for the fiscal year ended December 31, 2025. https://www.sec.gov/Archives/edgar/data/927628/000092762826000024/cof-20251231.htm
- Equal Credit Opportunity Act, Regulation B, 12 CFR Part 1002 (as cited in Part 3 via the FDIC Consumer Compliance Examination Manual, Section V-7).
- Project Part 3: `notebooks/04_model_comparison.ipynb` (rendered: `reports/04_model_comparison.html`).
