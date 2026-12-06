# Part 4 Handoff for Final Report Integration (Chen Liu → Yihan)

**Report-ready section:** `reports/05_data_analysis.md` (Section 4, "Data Analysis and Credit Risk Insights"; numbered 4.1–4.6, renumber as needed).
**Calculations:** `notebooks/05_data_analysis.ipynb` (reads saved outputs only; no model retrained, split unchanged, Part 3 recommendation unchanged).
**Tables:** `outputs/data_analysis/`.

## Key findings

1. **Repayment history dominates.** Default: 11.7% never late in six months (n = 19,918) → 70.3% late every month (n = 1,340). `MAX_DELAY`, `PAY_1`, `N_MONTHS_DELAYED` = 43.3% of XGBoost SHAP.
2. **Payment behavior beyond bill size.** Paid nothing on a positive bill: 52.5% default (n = 2,219); paid in full: 13.9% (n = 6,819). Bill size alone: 20.1–24.8%.
3. **Limit and utilization.** Limit ≤ 50k: 31.8% vs. > 500k: 11.2%; gradient persists within repayment groups (not late in Sept.: 19.9% → 10.3%). Utilization is U-shaped. Not causal.
4. **EDA explains the models.** Same top features in both views; `LIMIT_BAL` and `PAY_2`–`PAY_6` are redundant with delay summaries; U-shaped / conditional variables (utilization, `BILL_AMT1`) matter more in the model than alone; non-linear patterns are consistent with RF/XGBoost beating LR by 0.024–0.028 AUC.
5. **Blind spot: first-time defaults.** 36.6% of test defaulters were never late; the recommended model flags 27.5% of them. Risk for ages 51+ understated (24.1% predicted vs. 28.4% observed, n = 363).

## Figures

**Main report:** Figure 2 (`figures/fig2_default_by_pay1.png`), Figure 6 (`figures/data_analysis/fig6_default_by_delay_history.png`), Figure 8 (`figures/data_analysis/fig8_default_by_payment_ratio.png`), Figure 9 (`figures/data_analysis/fig9_eda_vs_model_importance.png`), Figure 10 (`figures/data_analysis/fig10_recall_by_repayment_status.png`).

**Appendix:** Figures 1, 3, 4, 5 (`figures/fig1`–`fig5`), Figure 7 (`figures/data_analysis/fig7_limit_within_repayment_status.png`); tables `data_audit_checks.csv`, `default_rate_by_group.csv`, `eda_model_alignment.csv`, `segment_performance.csv`, `gains_table_recommended.csv`.

Captions are listed at the end of `reports/05_data_analysis.md`.

## Business implications (conceptual, not Capital One outcomes)

- Repayment and payment-to-bill signals are the most useful inputs for existing-account risk assessment and monitoring.
- Ranking by predicted risk: riskiest 10% of test clients contain 32.3% of defaults; riskiest 20% contain 50.6% (KS = 0.42).
- A PD model is only one input to expected credit loss; exposure and loss severity are not in this dataset.
- Capital One's 2025 10-K describes reliance on models for grading loans, extending credit and pricing, and warns that historical-data models may not predict future outcomes. Cite it only for those statements.

## Limitations to keep

2005 Taiwan data, six months of history; undocumented and inconsistent repayment codes; associations not causation; removing protected attributes ≠ fairness; 5:1 cost ratio is illustrative; **the study does not estimate performance on Capital One's real customers.**

## Unresolved concerns for human review

- **Ages 51+ calibration gap** (understated by about 4 points after age was removed). Small group, but it should be mentioned next to the Part 3 fairness discussion.
- **Repayment coding:** code 1 appears almost only in September. This does not invalidate results but affects `MAX_DELAY` levels.
- **10-K citations:** the statements used were located in the filing's Item 1A (Risk Factors) and the auditor's critical audit matter on the allowance. Before submission, confirm the page numbers in the PDF/HTML version you cite.
- **Not re-run by Part 4:** the existing notebooks 01–04 were not modified.
