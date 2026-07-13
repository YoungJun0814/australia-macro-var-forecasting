# Son_TSA_project: Australia

Student: Youngjun Son
Download date: 2026-06-20

## Executive Summary

This project studies Australian real GDP growth, inflation, and the short-term interest rate using quarterly data. The raw data are transformed manually into annualized real GDP growth, annualized inflation, and, where needed, the quarterly change in the short-term interest rate.

The preferred full-sample stationary VAR uses `Delta r_t` and lag 6. A level-rate `r_t` VAR is also estimated as a sensitivity check.
The smoothing comparison selects Holt as the best model by out-of-sample RMSE for the last 20 quarters.
In the recursive forecast comparison, VAR RMSE is 9.294 and AR(4) RMSE is 9.158; the performance difference is modest.
Cointegration conclusion: No raw-level cointegration evidence; do not estimate VECM.

## Required Assignment Sections

1. Stationarity analysis is implemented with ADF and KPSS tests for raw and transformed variables.
2. Smoothing analysis compares SES, Holt, and Holt-Winters on real GDP.
3. VAR ordering and recursive identification are discussed for both required orderings.
4. VAR estimation includes Granger causality, IRFs, and FEVD for both orderings and both interest-rate specifications.
5. Forecasting compares the selected VAR with AR(4) for real GDP growth.
6. Cointegration between raw price index and real GDP is tested with Engle-Granger and Johansen methods.
7. VECM is conditional: it is not estimated unless cointegration is robust.

## Methodological Notes

The full sample is used to satisfy the longest-sample instruction. Because Australian inflation and interest-rate dynamics change across monetary regimes, post-1984 and post-1993 robustness samples are also generated.

The assignment denotes the monetary-policy variable as `r_t`. In the full sample, the short-term rate level is not stationary, so the preferred stationary VAR uses `Delta r_t`. The level `r_t` model is reported as sensitivity evidence.