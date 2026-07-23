# Australian Macroeconomic VAR and Forecasting

[![Tests](https://github.com/YoungJun0814/australia-macro-var-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/YoungJun0814/australia-macro-var-forecasting/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Data: FRED](https://img.shields.io/badge/Data-FRED-0A5CAA)](DATA_ATTRIBUTION.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible time-series econometrics project on Australian real GDP growth, inflation, and short-term interest rates. The analysis combines stationarity testing, exponential smoothing, vector autoregression, recursive forecasting, impulse responses, forecast error variance decomposition, and cointegration testing.

**Project outputs:** [full report](reports/analysis_report.pdf) | [executive summary](reports/analysis_summary.md) | [technical review](reports/technical_review.md) | [data attribution](DATA_ATTRIBUTION.md)

## Research Question

> How do Australian output growth, inflation, and short-term interest rates interact dynamically, and does a multivariate VAR improve one-step GDP-growth forecasts over simpler benchmarks?

## Project at a Glance

| Item | Design |
|---|---|
| Country and frequency | Australia, quarterly |
| Common raw sample | 1968Q1-2025Q1, 229 observations |
| Preferred system | Stable VAR(6) in inflation, real GDP growth, and the change in the 3-month rate |
| Forecast design | Expanding-window, one-step-ahead evaluation |
| Forecast holdout | 2020Q2-2025Q1, 20 observations |
| Identification | Two recursive Cholesky orderings, with the rate ordered last |
| Long-run conclusion | No robust raw-level cointegration; VECM not estimated |

## Key Findings

- The preferred full-sample specification is a stable VAR(6) using annualized real GDP growth, annualized GDP-deflator inflation, and the quarterly change in the 3-month interbank rate.
- The full-sample rate level is non-stationary. A level-rate VAR is retained as sensitivity evidence, while the stationary rate-change model is preferred.
- Additive Holt-Winters narrowly produces the lowest 20-quarter real-GDP-level RMSE, although its advantage over Holt is small.
- The COVID-19 contraction dominates squared forecast errors in the full holdout. VAR and AR(4) therefore perform similarly, and the historical-mean benchmark has the lowest RMSE.
- Across 24 pairwise Diebold-Mariano tests, no loss difference remains significant at 5% after Holm correction. This does not prove equal accuracy because the 20- and 13-forecast windows have limited power.
- Pairwise Granger tests find predictive content from rate changes to both inflation and output growth, and from output growth to rate changes. These are predictive relationships, not structural causal effects.
- At a 20-quarter horizon under the preferred recursive ordering, own shocks explain 90.8% of inflation, 89.4% of GDP-growth, and 85.6% of rate-change forecast-error variance; these shares remain ordering-dependent.
- Engle-Granger and BIC-selected Johansen tests do not provide robust raw-level cointegration evidence, so a VECM is deliberately not estimated.

## Forecast Performance

![Recursive one-step GDP growth forecasts](figures/figure_06_forecast_comparison.png)

*Expanding-window forecasts share the same forecast origins. The 2020 contraction and rebound explain much of the full-sample RMSE.*

Machine-readable point metrics are available in [`tables/forecast_model_metrics.csv`](tables/forecast_model_metrics.csv); forecast-accuracy tests are in [`tables/forecast_dm_tests.csv`](tables/forecast_dm_tests.csv).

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

The Diebold-Mariano tests compare every model pair under squared and absolute loss in both windows. Holm correction is applied separately within each window-loss family (six pairwise tests). None of the 24 adjusted p-values is below 0.05. The result is intentionally conservative: the VAR does not beat every simple benchmark, and non-rejection in these short, disruption-heavy windows is not evidence that the models are equivalent.

## Data and Transformations

The three source series are downloaded from FRED. Real GDP and the GDP deflator originate from the IMF and are seasonally adjusted; the OECD interbank-rate series is not seasonally adjusted.

![Australian macroeconomic variables in levels](figures/figure_01_raw_variables.png)

*The raw levels reveal strong trends, changing monetary regimes, and the unusually large COVID-19 output movement.*

![Stationary transformations used in the preferred VAR](figures/figure_02_transformed_variables.png)

*The preferred VAR uses annualized log growth rates and the quarterly change in the short-term rate.*

| Variable | Preferred transformation |
|---|---|
| Real GDP | `400 * diff(log(real GDP))` |
| GDP deflator | `400 * diff(log(GDP deflator))` |
| 3-month interbank rate | First difference in percentage points |

### Why the GDP deflator instead of CPI?

The project links real output growth to an economy-wide price measure. The GDP deflator covers prices of domestically produced final goods and services and is therefore conceptually aligned with GDP from the national accounts. CPI instead measures the cost of a household consumption basket, including imported consumer goods. The deflator is a modeling choice suited to the output-focused system, not a claim that it is universally preferable; a CPI-based specification would be a useful extension.

## Real GDP Smoothing

![Real GDP smoothing forecasts](figures/figure_03_smoothing_forecasts.png)

*SES, Holt, additive Holt-Winters, and a naive last-value benchmark are evaluated over the same final 20 quarters. Holt-Winters has the lowest RMSE, but only narrowly beats Holt.*

| Model | OOS RMSE | OOS MAE |
|---|---:|---:|
| Holt-Winters additive | **15,245.7** | **12,030.1** |
| Holt | 15,308.8 | 12,141.7 |
| SES | 46,828.1 | 42,052.8 |
| Naive last value | 46,828.1 | 42,052.9 |

## VAR Specification and Dynamic Interactions

The preferred reduced-form model is

$$
\mathbf{x}_t = \mathbf{c} + \sum_{i=1}^{6}\mathbf{A}_i\mathbf{x}_{t-i} + \mathbf{u}_t,
\qquad
\mathbf{x}_t = [\pi_t,\ g_t,\ \Delta r_t]^{\prime},
$$

where $\pi_t$ is annualized GDP-deflator inflation, $g_t$ is annualized real GDP growth, and $\Delta r_t$ is the quarterly change in the 3-month rate. The preferred VAR is stable and its reported residual-whiteness p-value is 0.134.

### Full Pairwise Granger Results

| Causing variable | Response variable | p-value | 5% decision |
|---|---|---:|---|
| GDP growth | Inflation | 0.3270 | Do not reject |
| Rate change | Inflation | **0.0042** | **Reject no predictive content** |
| Inflation | GDP growth | 0.5705 | Do not reject |
| Rate change | GDP growth | **0.0168** | **Reject no predictive content** |
| Inflation | Rate change | 0.4349 | Do not reject |
| GDP growth | Rate change | **0.0002** | **Reject no predictive content** |

Granger results are invariant to reordering of the reduced-form system. Orthogonalized IRFs and FEVD are not: they depend on the recursive Cholesky ordering, so both requested orderings are generated and compared.

![Full-sample orthogonalized impulse responses](figures/irf_grid_full_delta_rate_order_pi_y_r.png)

*Full-sample orthogonalized IRFs for the preferred stationary VAR. The blue line is the estimated response and the dashed lines are uncertainty bands. Responses are interpreted cautiously because recursive identification is ordering-dependent.*

<details>
<summary><strong>Open the IRF and robustness gallery</strong></summary>

### Alternative Cholesky Ordering

![Alternative-order full-sample impulse responses](figures/irf_grid_full_delta_rate_order_y_pi_r.png)

### Post-1984 and Post-1993 Stationary-VAR Checks

<p align="center">
  <img src="figures/irf_grid_post_1984_delta_rate_order_pi_y_r.png" alt="Post-1984 impulse-response grid" width="49%">
  <img src="figures/irf_grid_post_1993_delta_rate_order_pi_y_r.png" alt="Post-1993 impulse-response grid" width="49%">
</p>

### Monetary-Policy Shock Responses Across Regimes

<p align="center">
  <img src="figures/irf_policy_shock_post_1984_delta_rate_order_pi_y_r.png" alt="Post-1984 policy-shock responses" width="49%">
  <img src="figures/irf_policy_shock_post_1993_delta_rate_order_pi_y_r.png" alt="Post-1993 policy-shock responses" width="49%">
</p>

The smoother post-1984 and post-1993 responses show why a single 1968-2025 regime should not be treated as structurally homogeneous.

### Interest-Rate Level Sensitivity

![Level-rate VAR impulse responses](figures/irf_grid_full_level_rate_order_pi_y_r.png)

The level-rate model preserves the assignment's $r_t$ specification as a sensitivity check. It is not preferred because the rate level is non-stationary over the full sample and its residual-whiteness result is borderline.

</details>

### Forecast Error Variance Decomposition

The preferred full-sample ordering is inflation, GDP growth, and the rate change. At the 20-quarter horizon, the orthogonalized FEVD is:

| Response | Inflation shock | GDP-growth shock | Rate-change shock |
|---|---:|---:|---:|
| Inflation | **90.8%** | 3.4% | 5.9% |
| GDP growth | 5.1% | **89.4%** | 5.5% |
| Rate change | 3.4% | 11.0% | **85.6%** |

Most forecast uncertainty remains attributable to each variable's own innovation. The largest cross-variable share is the 11.0% contribution of GDP-growth shocks to rate-change uncertainty. As with the orthogonalized IRFs, these are reduced-form, ordering-dependent decompositions rather than structural causal estimates. Full horizon-by-horizon results are available in [`tables/var_fevd_full_delta_rate_order_pi_y_r.csv`](tables/var_fevd_full_delta_rate_order_pi_y_r.csv).

## Cointegration and the VECM Decision

<p align="center">
  <img src="figures/figure_07_raw_levels_cointegration.png" alt="Raw GDP and GDP-deflator levels" width="49%">
  <img src="figures/cointegration_residual_raw_gdp_deflator_on_real_gdp.png" alt="Residual from raw-level cointegrating regression" width="49%">
</p>

*The trending levels appear visually related, but the residual path is not enough to establish cointegration. Formal Engle-Granger inference uses cointegration-specific critical values, and Johansen tests provide an additional system-based check.*

Raw-level Engle-Granger tests do not reject the null of no cointegration in either regression direction under constant or constant-plus-trend specifications. BIC-selected Johansen tests also fail to reject rank zero. The evidence therefore does not justify an error-correction term, and no VECM is estimated.

<details>
<summary><strong>Open the log-level cointegration robustness figure</strong></summary>

![Log-level cointegration robustness check](figures/figure_07b_log_levels_cointegration.png)

Log levels are retained as sensitivity evidence. They do not overturn the assignment-specified raw-level conclusion.

</details>

## Analytical Workflow

```mermaid
flowchart TD
    A["FRED quarterly series"] --> B["Align the common 1968Q1-2025Q1 sample"]
    B --> C["ADF and KPSS tests"]
    C --> D["Stationary transformations"]
    D --> E["Smoothing model comparison"]
    D --> F["VAR lag selection and diagnostics"]
    F --> G["Granger tests, IRFs, and FEVD"]
    F --> H["Expanding-window forecast evaluation"]
    B --> I["Engle-Granger and Johansen tests"]
    I --> J{"Robust cointegration?"}
    J -- "No" --> K["Do not estimate VECM"]
    E --> L["Tables, figures, and report"]
    G --> L
    H --> L
    K --> L
```

## Repository Structure

```text
.
|-- src/                         # Analysis and PDF report builders
|-- tests/                       # Transformation, metric, and output checks
|-- data/README.md               # Regeneration instructions; source CSVs ignored
|-- figures/                     # Generated charts, IRFs, and diagnostics
|-- tables/                      # Generated tests, coefficients, and forecasts
|-- reports/                     # Summary, technical review, JSON, and PDF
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
- Forecast comparisons include Diebold-Mariano tests with Holm correction; short holdouts limit power, so non-rejection does not establish equal accuracy.

## License

Source code is released under the [MIT License](LICENSE). Source data are separately governed by IMF, OECD, and FRED terms; see [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).
