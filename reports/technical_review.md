# Technical and Theoretical Review

## Data Scope

- Aligned quarterly sample: 1968Q1-2025Q1, 229 observations.
- Preferred VAR estimation sample: 1968Q2-2025Q1, 228 complete transformed observations.
- Real GDP and the GDP deflator are seasonally adjusted IMF series retrieved through FRED.
- The 3-month interbank rate is an OECD quarterly series that is not seasonally adjusted.

## Stationarity and Specification

- Real GDP and the GDP deflator are modeled as annualized log changes.
- The full-sample 3-month rate level is non-stationary, while its first difference is stationary; the preferred VAR therefore uses the rate change.
- Full-sample inflation receives conflicting ADF and KPSS evidence. Post-1984 and post-1993 estimates are robustness checks, and policy interpretation remains cautious.
- The preferred full-sample Delta-rate VAR(6) is stable and passes the reported residual-whiteness check.

## Identification

- Granger tests concern predictive content, not structural causality.
- Orthogonalized IRFs and FEVD use recursive Cholesky identification and depend on variable ordering.
- Both `[inflation, output growth, rate change]` and `[output growth, inflation, rate change]` orderings are reported.
- The rate is ordered last when interpreted as a policy innovation, meaning it can react contemporaneously to inflation and output information while those variables react to the rate only with a lag.

## Forecast Design

- All forecasts are one-step ahead with an expanding training window.
- The VAR lag is selected on the initial training sample and held fixed during the holdout.
- The same 20 forecast origins are used for VAR, AR(4), naive last-value, and historical-mean models.
- The full holdout begins in 2020Q2, so pandemic contraction and rebound observations dominate RMSE.
- A 2022Q1-2025Q1 stability window is reported separately, but its 13 observations are descriptive rather than a new model-selection sample.
- Pairwise Diebold-Mariano tests use squared and absolute loss, a small-sample correction, and Holm adjustment within each window-loss family.
- No adjusted p-value is below 0.05. Because the windows contain only 20 and 13 forecasts, non-rejection is not evidence of equivalent predictive accuracy.
- The historical-mean benchmark has the lowest RMSE in both windows. The project therefore makes no claim that VAR is the best forecasting model.

## Cointegration and VECM

- Engle-Granger tests are run in both regression directions with constant and trend specifications.
- Johansen trace and maximum-eigenvalue tests are reported across deterministic and lag specifications; the report emphasizes the BIC-selected lag-difference setup.
- Raw-level evidence does not robustly reject no cointegration, so a VECM is not estimated.
- Log-level tests are sensitivity evidence and do not override the assignment-specified raw-level conclusion.

## Remaining Limitations

- The observational VAR does not establish structural causal effects.
- FRED observations are revised over time, so exact numerical replication requires a dated data vintage.
- The long sample spans major monetary-policy and inflation regimes.
- Forecast-accuracy tests over 20 and 13 observations have limited power and do not support formal superiority or equivalence claims.
