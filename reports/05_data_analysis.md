
# 4. Data Analysis and Credit Risk Insights

*Author: Chen Liu. Calculations: `notebooks/05_data_analysis.ipynb`. Supporting tables: `outputs/data_analysis/`. Figures 1–5: `figures/`; Figures 6–10: `figures/data_analysis/`.*

## 4.1 Data Overview and Analysis Approach

The analysis uses the UCI *Default of Credit Card Clients* dataset (Yeh & Lien, 2009): 30,000 credit card clients of a Taiwanese issuer, with monthly repayment status, bill amounts, and payment amounts for April–September 2005. Each client is scored at the end of September 2005, and the target is default on the payment due in October 2005. All model inputs therefore describe the period before the outcome. Strongly predictive repayment history is legitimate historical information, not target leakage.

The preprocessing pipeline removed 35 records with identical values across all non-ID columns, leaving 29,965 observations, including 6,630 defaults (22.1%). Because distinct clients may share the same observed characteristics, this deduplication rule is treated as a preprocessing assumption rather than a confirmed correction of duplicate customer identities. The data were split once, stratified by default, into training (20,975), validation (4,495), and test (4,495) sets, with default rates ranging from 22.11% to 22.14%. No client identifier appears in more than one split. Model selection and decision thresholds in Parts 2 and 3 used validation data only.

An audit of the preparation steps identified no errors requiring correction under the adopted preprocessing rules (`outputs/data_analysis/data_audit_checks.csv`). Two data features are carried forward as limitations. First, repayment codes −2 and 0, which make up approximately 67% of monthly status values, are not defined in the official codebook. Second, the code for a one-month delay appears in 12.3% of September values but in at most 0.09% of earlier months, suggesting inconsistent coding across months.

Default rates are computed within groups of the cleaned sample, with group sizes reported. To connect descriptive patterns with model behavior, each feature's marginal association, measured using univariate ROC-AUC on the training set, is compared with its XGBoost SHAP importance and permutation importance from Part 3. The recommended model's errors are then examined across borrower segments on the held-out test set.

## 4.2 Default Patterns Across Borrower Characteristics

**Class imbalance.** With 22.1% defaults (Figure 1), a model that predicts no defaults would achieve approximately 77.9% accuracy while failing to identify any actual defaulters. This motivates the use of ranking and detection metrics rather than relying on accuracy alone.

**Repayment history is the strongest pattern.** Default rates increase with the frequency of past delays: from 11.7% among clients never late during the six-month observation period (n = 19,918), to 29.9% after one late month (n = 4,405), and to 70.3% for clients late in all six months (n = 1,340) (Figure 6). Default risk also increases with repayment-delay severity: clients whose worst recorded status was two months late have a default rate of 43.6% (n = 7,187), compared with 62.8% for those whose worst status was three or more months late (n = 1,192). The most recent month is especially informative: default rates are 13.8% for clients with no September delay, 34.0% for those one month late, and 69.5% for those two or more months late (Figure 2). These repayment measures are strongly correlated (Spearman ρ = 0.88 between the number of delayed months and the worst recorded delay), indicating that they capture overlapping dimensions of borrower repayment behavior rather than independent sources of risk.

**Payment behavior adds information that bill size does not.** Clients who paid nothing in September on a positive August bill had an observed default rate of 52.5% (n = 2,219), compared with 13.9% among clients who paid their bills in full (n = 6,819) (Figure 8). In contrast, default rates across September bill-amount bands varied only between 20.1% and 24.8%. This suggests that payment behavior is more informative than the absolute bill amount when identifying credit risk in this sample.

**Higher credit limits are associated with lower default.** The observed default rate declines from 31.8% among clients with credit limits of NT$50,000 or less to 11.2% among those with credit limits above NT$500,000 (Figure 3). Part of this association reflects differences in repayment behavior: 32.5% of low-limit clients were late in September, compared with 14.9% of clients whose limits exceeded NT$200,000. However, the association persists within repayment-status groups. Among clients who were not late in September, default rates declined from 19.9% to 10.3% across the credit-limit groups (Figure 7). Because credit limits may reflect prior issuer screening and information not observed in the dataset, including income and credit history, this association should not be interpreted as evidence that increasing a credit limit causally reduces default risk.

**Utilization is non-linear.** Default rates are lowest at utilization levels between 0% and 25% (approximately 17%) and rise above 100% utilization (30.1% for September and 34.2% for the six-month average). However, default risk is also elevated among clients with zero or negative balances: 24.8% for September utilization and 34.9% for a zero or negative six-month average (n = 1,041) (Figure 4). These values follow from the utilization definition, `bill / limit`. Negative bill balances occur for 590 clients, zero bill balances for 1,978 clients, and bills exceeding the credit limit for 2,115 clients. Such observations can arise from credit balances, account activity, interest, fees, or balances above the assigned limit. They are retained rather than automatically classified as data errors.

**Demographic differences are modest.** Observed default rates are 24.2% for men and 20.8% for women, with default rates ranging from 20.4% to 26.8% across age groups (Figure 5; the 61+ age group contains 272 observations). These differences are descriptive and may reflect other observed or unobserved factors, including income, credit limits, or product usage. They do not establish causal effects or justify differential treatment based on sex, age, or marital status. These variables also raise regulatory and fairness considerations in US consumer lending under the Equal Credit Opportunity Act and Regulation B.

## 4.3 Key Predictors and Model Interpretation

To distinguish marginal association from model-based importance, two related measures are considered. **Raw univariate ROC-AUC** evaluates how well each feature ranks default outcomes in its original numerical direction. **Direction-adjusted AUC strength**, defined as `max(AUC, 1 − AUC)`, measures univariate discriminatory strength regardless of direction. Both measures are calculated using the training set. A value close to 0.5 indicates weak univariate discrimination. Neither measure establishes causality or fully captures nonlinear relationships.

The descriptive patterns largely explain the behavior of the trained models (Figure 9; `outputs/data_analysis/eda_model_alignment.csv`).

**Agreement.** The three features with the strongest marginal association are `N_MONTHS_DELAYED` (raw AUC = 0.729), `MAX_DELAY` (0.711), and `PAY_1` (0.690). The same three variables rank highest in the full-feature XGBoost model by SHAP importance, together accounting for 43.3% of total mean absolute SHAP importance. They are also among the four most important features according to permutation importance for both tree-based models. Demographic variables are comparatively weak in both views, with direction-adjusted marginal strength no greater than 0.522 and SHAP shares no greater than 2.8%. Removing the selected sensitive attributes changes XGBoost test ROC-AUC only slightly, from approximately 0.776 to 0.775 (Part 3).

**Differences.** Some features display relatively strong marginal associations but contribute less additional information once other predictors are included. `LIMIT_BAL` has the sixth-strongest direction-adjusted marginal association but accounts for only approximately 4.2% of total SHAP importance. It is correlated with September repayment status (Spearman ρ = −0.30) and utilization (ρ = −0.41), suggesting that some of its predictive information overlaps with other features. Similarly, the monthly repayment-status variables `PAY_2`–`PAY_6` each have raw univariate AUC values of approximately 0.59–0.64 but individually contribute less than 1% of total SHAP importance. This is consistent with information redundancy between the monthly statuses and engineered repayment-history summaries.

The reverse pattern also occurs. Utilization features have relatively weak marginal ranking performance (raw AUC approximately 0.55–0.57), partly because their U-shaped relationships cannot be fully represented by a single directional ranking measure. Nevertheless, `UTIL_1` and `UTIL_AVG` each account for approximately 4.7% of total mean absolute SHAP importance.

`BILL_AMT1` has weak univariate discriminatory power (raw ROC-AUC = 0.482; direction-adjusted AUC strength = 0.518), yet ranks fourth in the full-feature XGBoost model by mean absolute SHAP importance (7.6%). This contrast is consistent with the feature contributing predictive information conditionally on other variables, such as credit limit and payment behavior. However, this analysis does not establish a specific interaction or causal relationship.

Different importance measures also answer different questions. Logistic Regression concentrates its permutation importance on `N_MONTHS_DELAYED` (ROC-AUC drop = 0.143) and ranks `PAY_1` only twelfth, whereas the tree-based models distribute predictive importance across several related repayment-delay variables. Because correlated inputs can share or redistribute importance, these rankings should not be interpreted as independent causal contributions.

**Linear versus non-linear models.** Random Forest and XGBoost outperform Logistic Regression by approximately 0.024 and 0.028 test ROC-AUC, respectively, with bootstrap confidence intervals excluding zero. The difference between XGBoost and Random Forest is much smaller, approximately 0.004 ROC-AUC, and its bootstrap confidence interval includes zero (Part 3). Therefore, the observed results support the advantage of the tree-based approaches over the fitted Logistic Regression baseline, but do not establish that XGBoost is definitively superior to Random Forest.

The EDA identifies several relationships that are not directly represented by a simple linear predictor using the current feature specification: the sharp increase in default risk following a late payment, non-monotone patterns across the repayment-status codes −2, −1, and 0 (default rates of 13.5%, 14.7%, and 10.8%, respectively, by worst status), and U-shaped utilization and payment patterns. These characteristics are consistent with the observed predictive advantages of tree-based models, which can represent nonlinear thresholds and interactions. However, this is an interpretation consistent with the evidence rather than a formally established causal explanation of the performance difference.

**Interpretive cautions.** Association, predictive importance, statistical significance, and causation are distinct concepts. SHAP and permutation importance describe how the fitted models use features in this dataset, not how changing those features would affect default behavior. A statistically supported predictive difference is not necessarily large enough to be important in business decisions. Conversely, the observed difference between 13.9% and 52.5% default rates across payment-behavior groups is practically meaningful as a risk-association pattern, even though causality has not been established.

**Where the patterns stop working.** Because the recommended model relies heavily on repayment history, it performs less effectively for clients without prior recorded delays. The recommended model is XGBoost trained without the selected sensitive attributes, evaluated using the validation-selected illustrative cost threshold of 0.17.

In the held-out test set, 364 of 995 defaulters (36.6%) had no recorded late payments during the preceding six months, and the model flags only 27.5% of these clients. Overall, 95.8% of missed defaulters were not late in September. Recall is 43.4% among clients without a September delay, compared with 94.0% for clients one month late and 99.7% for those two or more months late (Figure 10).

Predicted and observed default rates agree within approximately two percentage points across most of the examined borrower segments. One notable exception is clients aged 51+, for whom average predicted default risk is 24.1% compared with an observed default rate of 28.4% (n = 363). This discrepancy highlights the importance of segment-level calibration monitoring even when sensitive variables are excluded from model training.

## 4.4 Implications for Consumer Credit Risk Management

The following implications are conceptual applications of findings from a public historical dataset. They are not verified Capital One outcomes, and the models developed in this project are not deployed by Capital One.

Capital One's 2025 Form 10-K describes its use of quantitative models, and in some cases artificial intelligence, in activities such as grading loans, extending credit, and pricing products. It also identifies limitations associated with historical-data-based models and their ability to predict future outcomes (Item 1A, Risk Factors).

- **Automated underwriting and risk assessment.** Recent repayment history, delayed-payment frequency, and payment-to-bill ratios contain substantial predictive information, with credit limits and utilization adding further signals. Since these variables require existing account history, the findings are more directly applicable to conceptual existing-account risk assessment and monitoring than to underwriting entirely new applicants with no repayment history.

- **Credit loss forecasting.** The models estimate the probability of default rather than monetary credit losses. A complete expected credit loss calculation also requires information about exposure at default and loss given default, neither of which is directly available in this dataset. Capital One's allowance for credit losses involves forward-looking estimates informed by historical data, forecasting models, and qualitative judgments, as described in its 2025 Form 10-K. A probability-of-default model could support such a process, but it cannot replace a complete credit loss forecasting framework.

- **Credit line and collection management.** Ranking borrowers by predicted risk can help prioritize accounts for monitoring or additional review. In the held-out test set, the highest-risk 10% of clients contain 32.3% of all observed defaults, with a default rate of 71.3%, approximately 3.2 times the overall average. The highest-risk 20% contain 50.6% of defaults (KS statistic approximately 0.42; `outputs/data_analysis/gains_table_recommended.csv`). Repayment delays and non-payment on positive bills provide potential monitoring signals. However, the relatively low recall for clients without prior delays indicates that such signals are more effective for identifying visible repayment deterioration than for anticipating defaults without warning signs.

- **Model risk management.** Historical data, distribution shift, ambiguous repayment codes, model interpretability, and group-level prediction discrepancies all highlight the need for independent validation and ongoing monitoring. A model intended for practical lending decisions would require evaluation on a representative target population, assessment of regulatory and fairness risks, and periodic recalibration or redevelopment where warranted.

## 4.5 Limitations

- **Data age and geography.** The dataset describes one Taiwanese credit card issuer in 2005, using six months of account history. Borrower populations, financial products, regulation, and economic conditions may differ substantially from those of a modern US lender. Capital One's portfolio has also changed materially, including its acquisition of Discover, completed on May 18, 2025. **This study does not estimate how these models would perform on Capital One's actual customer population.**

- **Representativeness and missing information.** The dataset lacks important borrower and credit information, including income, external credit bureau history, and monetary loss severity. Consequently, several observed patterns, including those involving credit limits and unusual account balances, cannot be fully explained.

- **Deduplication assumption.** The removal of 35 records with identical non-ID values assumes that these observations were redundant. Because distinct clients may share identical recorded characteristics, this preprocessing decision may have excluded valid observations. The impact of retaining these records was not separately evaluated.

- **Data coding.** Repayment-status codes −2 and 0 are undocumented in the official codebook, and the apparent inconsistency in one-month-delay coding across months introduces uncertainty into repayment-severity interpretation. These limitations particularly affect features summarizing historical repayment statuses.

- **Causal interpretation.** The observed associations do not establish causal effects. SHAP and permutation importance describe predictive relationships within fitted models and should not be interpreted as evidence that changing a particular feature would reduce default risk.

- **Fairness.** Removing sex, age, and marital status from the model does not guarantee fair treatment. Differences across demographic groups may remain because other variables are correlated with protected characteristics or because groups have different underlying risk distributions. The recommended model also understates average risk for clients aged 51+ by approximately four percentage points in the held-out test sample.

- **Illustrative decision costs.** The false-negative to false-positive cost ratio of 5:1 used to select the 0.17 decision threshold is an illustrative assumption, not an estimate of Capital One's actual financial costs. Alternative cost structures or operational constraints could lead to different thresholds and recommendations.

## 4.6 Key Findings

1. **Repayment history dominates default-risk prediction.** Observed default rates rise from 11.7% among clients with no recorded delays to 70.3% among those late in all six months. The three primary repayment-delay features account for 43.3% of total mean absolute SHAP importance in the full-feature XGBoost model.

2. **Payment behavior provides additional risk information beyond bill size.** Clients paying nothing on a positive bill have an observed default rate of 52.5%, compared with 13.9% among those paying in full.

3. **Credit limits and utilization reflect non-causal and nonlinear risk relationships.** Both variables are associated with observed defaults, but their relationships may reflect prior credit screening, borrower behavior, and overlapping information rather than independent causal effects.

4. **Descriptive analysis helps explain model performance.** Strong repayment-history associations match the models' highest-ranked predictive features. Correlated variables and nonlinear utilization patterns are consistent with the observed 0.024–0.028 ROC-AUC advantage of tree-based models over Logistic Regression.

5. **Defaults without previous recorded delays are a major limitation.** Among test-set defaulters, 36.6% were never late during the preceding six months, and the recommended model identifies only 27.5% of this subgroup at the selected decision threshold.

### Figures for this section

| Figure | File | Caption |
|---|---|---|
| 1 | `figures/fig1_class_balance.png` | Class balance: 6,630 of 29,965 observations (22.1%) have a default outcome. |
| 2 | `figures/fig2_default_by_pay1.png` | Default rate by September repayment status, including group sizes. |
| 3 | `figures/fig3_default_by_limit.png` | Default rate by credit limit (NT$). |
| 4 | `figures/fig4_default_by_utilization.png` | Default rate by September utilization, defined as bill amount divided by credit limit. |
| 5 | `figures/fig5_default_by_age.png` | Default rate by age group (descriptive comparison only). |
| 6 | `figures/data_analysis/fig6_default_by_delay_history.png` | Default rate by number of delayed months and worst recorded repayment status, April–September 2005. |
| 7 | `figures/data_analysis/fig7_limit_within_repayment_status.png` | Default rate by credit-limit group within September repayment-status groups. |
| 8 | `figures/data_analysis/fig8_default_by_payment_ratio.png` | Default rate by September payment as a proportion of the August bill. |
| 9 | `figures/data_analysis/fig9_eda_vs_model_importance.png` | Direction-adjusted univariate AUC strength on the training set compared with full-feature XGBoost SHAP importance. |
| 10 | `figures/data_analysis/fig10_recall_by_repayment_status.png` | Recall of the recommended XGBoost model by September repayment-status group, held-out test set, threshold 0.17. |

### References

- Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.

- UCI Machine Learning Repository. *Default of Credit Card Clients* (Dataset 350). https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

- Capital One Financial Corporation. *Form 10-K for the fiscal year ended December 31, 2025*. https://www.sec.gov/Archives/edgar/data/927628/000092762826000024/cof-20251231.htm

- Equal Credit Opportunity Act, Regulation B, 12 CFR Part 1002 (as cited in Part 3 via the FDIC Consumer Compliance Examination Manual, Section V-7).

- Project Part 3: `notebooks/04_model_comparison.ipynb` (rendered version: `reports/04_model_comparison.html`).
