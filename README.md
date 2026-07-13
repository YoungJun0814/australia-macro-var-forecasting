# Australian Macroeconomic VAR and Forecasting

[![Tests](https://github.com/YoungJun0814/australia-macro-var-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/YoungJun0814/australia-macro-var-forecasting/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An econometric analysis of Australian real GDP growth, inflation, and short-term interest rates using quarterly data, stationary VAR models, recursive forecasts, and cointegration tests.

![Expanding-window GDP growth forecasts](figures/figure_06_forecast_comparison.png)

Read the [full analysis report](reports/analysis_report.pdf), the [executive summary](reports/analysis_summary.md), or the [technical review](reports/technical_review.md).

## Research Question

How do Australian output growth, inflation, and short-term interest rates interact dynamically, and does a multivariate VAR improve one-step GDP-growth forecasts over simpler benchmarks?

## Key Findings

- The preferred full-sample specification is a stable VAR(6) using annualized real GDP growth, annualized GDP-deflator inflation, and the quarterly change in the 3-month interbank rate.
- The interest-rate level is non-stationary in the long sample; the level-rate VAR is retained only as sensitivity evidence.
- Additive Holt-Winters narrowly gives the lowest 20-quarter RMSE for the seasonally adjusted real-GDP level; its advantage over Holt is small.
- Over the full 2020Q2-2025Q1 forecast holdout, VAR and AR(4) performance is close because the COVID-19 contraction dominates squared errors.
- From 2022Q1 onward, VAR has modestly lower RMSE and MAE than AR(4), but the historical-mean benchmark remains stronger and the 13-observation window is too small for a statistical-superiority claim.
- The forecast evidence does not establish that the multivariate VAR improves on all simple benchmarks.
- Engle-Granger and BIC-selected Johansen tests do not provide robust raw-level cointegration evidence, so a VECM is deliberately not estimated.

## Data and Transformations

| Variable | Transformation used in the preferred VAR |
|---|---|
| Real GDP | `400 * diff(log(real GDP))` |
| GDP deflator | `400 * diff(log(GDP deflator))` |
| 3-month interbank rate | First difference in percentage points |

The three quarterly series are downloaded from FRED. Real GDP and the GDP deflator originate from the IMF and are seasonally adjusted; the OECD interbank-rate series is not seasonally adjusted. See [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).

## Method

1. Download and align the quarterly source series.
2. Test levels and transformations with ADF and KPSS specifications.
3. Compare SES, Holt, additive Holt-Winters, and naive smoothing forecasts.
4. Select VAR lags using information criteria subject to stability and residual diagnostics.
5. Estimate both requested Cholesky orderings and report Granger tests, orthogonalized IRFs, and FEVD.
6. Run expanding-window one-step forecasts against AR(4), naive last-value, and historical-mean benchmarks.
7. Test raw and log levels with Engle-Granger and Johansen procedures before deciding whether VECM is justified.

## Forecast Results

Machine-readable results are in `tables/forecast_model_metrics.csv`. The full holdout contains 20 one-step forecasts; the stability window contains 13.

| Window | Model | RMSE | MAE | MASE |
|---|---|---:|---:|---:|
| 2020Q2-2025Q1 | Historical mean | **8.600** | **4.921** | **1.309** |
| 2020Q2-2025Q1 | AR(4) | 9.158 | 5.839 | 1.554 |
| 2020Q2-2025Q1 | VAR | 9.294 | 5.581 | 1.485 |
| 2020Q2-2025Q1 | Naive last value | 12.626 | 6.519 | 1.735 |
| 2022Q1-2025Q1 | Historical mean | **1.696** | **1.511** | **0.402** |
| 2022Q1-2025Q1 | VAR | 2.050 | 1.554 | 0.414 |
| 2022Q1-2025Q1 | AR(4) | 2.115 | 1.981 | 0.527 |
| 2022Q1-2025Q1 | Naive last value | 3.088 | 1.538 | 0.409 |

## Repository Structure

```text
.
|-- src/                         # Analysis and PDF report builders
|-- tests/                       # Transformation, metric, and output checks
|-- data/README.md               # Regeneration instructions; source CSVs ignored
|-- figures/                     # Generated charts, IRFs, and diagnostics
|-- tables/                      # Generated tests, coefficients, and forecast results
|-- reports/                     # Executive summary, technical review, JSON, and PDF
|-- requirements.txt
`-- README.md
```

## Reproduce

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/YoungJun0814/australia-macro-var-forecasting.git
cd australia-macro-var-forecasting
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/australia_macro_var.py
python src/build_report.py
```

Run the regression suite with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Interpretation Limits

- The analysis is observational and does not identify structural causal effects without stronger restrictions.
- Orthogonalized IRFs and FEVD depend on the Cholesky ordering; both required orderings are reported.
- Full-sample inflation receives mixed ADF/KPSS evidence, so post-1984 and post-1993 estimates are treated as robustness checks.
- FRED observations can be revised, so a fresh run may not exactly match the committed report.
- The holdout starts during the COVID-19 disruption, and the post-2022 comparison is a small descriptive sensitivity window.
- Forecast comparisons use point metrics and do not establish statistically significant superiority.

## License

Source code is released under the [MIT License](LICENSE). Source data are separately governed by IMF, OECD, and FRED terms; see [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).
