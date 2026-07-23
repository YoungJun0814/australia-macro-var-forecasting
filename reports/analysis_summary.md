# Australian Macroeconomic VAR and Forecasting

Author: Youngjun Son
Download date: 2026-07-13

## Executive Summary

This project studies Australian real GDP growth, inflation, and the short-term interest rate using quarterly data. The raw data are transformed manually into annualized real GDP growth, annualized inflation, and, where needed, the quarterly change in the short-term interest rate.

The preferred full-sample stationary VAR uses `Delta r_t` and lag 6. A level-rate `r_t` VAR is also estimated as a sensitivity check.
The smoothing comparison selects Holt-Winters additive as the best model by out-of-sample RMSE for the last 20 quarters.
In the recursive forecast comparison, VAR RMSE is 9.294 and AR(4) RMSE is 9.158; the performance difference is modest.
The full holdout begins with the COVID-19 contraction. In the 2022Q1-2025Q1 stability window, VAR RMSE is 2.050 and AR(4) RMSE is 2.115; this sensitivity result is descriptive and uses only 13 forecasts.
Pairwise Diebold-Mariano tests find no significant loss differences at 5% after Holm correction across 24 window-loss-model comparisons; the short windows have limited power.
Cointegration conclusion: No raw-level cointegration evidence; do not estimate VECM.

## Analysis Coverage

1. Stationarity analysis is implemented with ADF and KPSS tests for raw and transformed variables.
2. Smoothing analysis compares SES, Holt, Holt-Winters, and a naive last-value benchmark on real GDP.
3. VAR ordering and recursive identification are discussed for both required orderings.
4. VAR estimation includes Granger causality, IRFs, and FEVD for both orderings and both interest-rate specifications.
5. Forecasting compares the selected VAR with AR(4), naive last-value, and historical-mean benchmarks for real GDP growth.
6. Pairwise Diebold-Mariano tests compare forecast accuracy under squared and absolute loss with Holm correction.
7. Cointegration between raw price index and real GDP is tested with Engle-Granger and Johansen methods.
8. VECM is conditional: it is not estimated unless cointegration is robust.

## Methodological Notes

The full sample is used to satisfy the longest-sample instruction. Because Australian inflation and interest-rate dynamics change across monetary regimes, post-1984 and post-1993 robustness samples are also generated.

The original course specification denotes the monetary-policy variable as `r_t`. In the full sample, the short-term rate level is not stationary, so the preferred stationary VAR uses `Delta r_t`. The level `r_t` model is reported as sensitivity evidence.
