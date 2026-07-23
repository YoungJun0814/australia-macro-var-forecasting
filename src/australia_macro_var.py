from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as student_t
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.api import VAR
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing
from statsmodels.tsa.stattools import adfuller, coint, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen, select_order as vecm_select_order
from statsmodels.tools.sm_exceptions import ConvergenceWarning, InterpolationWarning


warnings.simplefilter("ignore", InterpolationWarning)
warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", RuntimeWarning)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figures"
TABLE_DIR = PROJECT_ROOT / "tables"
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "reports"

for directory in [FIG_DIR, TABLE_DIR, DATA_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


STUDENT = "Youngjun Son"
COUNTRY = "Australia"
DOWNLOAD_DATE = date.today().isoformat()

FRED_SERIES = {
    "real_gdp": {
        "fred_id": "NGDPRSAXDCAUQ",
        "label": "Real GDP",
        "source": "https://fred.stlouisfed.org/series/NGDPRSAXDCAUQ",
        "unit": "Millions of Domestic Currency, seasonally adjusted",
    },
    "gdp_deflator": {
        "fred_id": "NGDPDSAIXAUQ",
        "label": "GDP deflator",
        "source": "https://fred.stlouisfed.org/series/NGDPDSAIXAUQ",
        "unit": "Index, seasonally adjusted",
    },
    "rate_3m": {
        "fred_id": "IR3TIB01AUQ156N",
        "label": "3-month interbank rate",
        "source": "https://fred.stlouisfed.org/series/IR3TIB01AUQ156N",
        "unit": "Percent, not seasonally adjusted",
    },
}

FRED_CSV_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
    + ",".join(item["fred_id"] for item in FRED_SERIES.values())
)


@dataclass
class VarSpec:
    name: str
    rate_col: str
    order_1: tuple[str, str, str]
    order_2: tuple[str, str, str]
    preferred: bool
    interpretation: str


VAR_SPECS = [
    VarSpec(
        name="delta_rate",
        rate_col="d_rate_3m",
        order_1=("inflation", "y_growth", "d_rate_3m"),
        order_2=("y_growth", "inflation", "d_rate_3m"),
        preferred=True,
        interpretation="stationary VAR with the quarterly change in the short-term rate",
    ),
    VarSpec(
        name="level_rate",
        rate_col="rate_3m",
        order_1=("inflation", "y_growth", "rate_3m"),
        order_2=("y_growth", "inflation", "rate_3m"),
        preferred=False,
        interpretation="sensitivity VAR using the short-term rate level",
    ),
]


def _float(value) -> float | None:
    if value is None:
        return None
    try:
        val = float(np.asarray(value).item())
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    except Exception:
        return None


def make_paths_portable(value):
    if isinstance(value, dict):
        return {key: make_paths_portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_paths_portable(item) for item in value]
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute():
            try:
                return path.resolve().relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                return value
    return value


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def make_quarter_label(index: pd.DatetimeIndex) -> pd.Series:
    periods = index.to_period("Q")
    return pd.Series([str(p).replace("Q", "Q") for p in periods], index=index)


def download_raw_data() -> pd.DataFrame:
    data = pd.read_csv(FRED_CSV_URL)
    data["Date"] = pd.to_datetime(data["observation_date"])
    data = data.drop(columns=["observation_date"]).set_index("Date")
    rename = {info["fred_id"]: name for name, info in FRED_SERIES.items()}
    data = data.rename(columns=rename)
    for col in data.columns:
        data[col] = pd.to_numeric(data[col].replace(".", np.nan), errors="coerce")
    aligned = data[list(FRED_SERIES.keys())].dropna().sort_index()
    aligned = aligned.asfreq("QS")
    aligned.index.name = "Date"
    return aligned


def transform_data(raw: pd.DataFrame) -> pd.DataFrame:
    transformed = pd.DataFrame(index=raw.index)
    transformed["real_gdp"] = raw["real_gdp"]
    transformed["gdp_deflator"] = raw["gdp_deflator"]
    transformed["rate_3m"] = raw["rate_3m"]
    transformed["log_real_gdp"] = np.log(raw["real_gdp"])
    transformed["log_gdp_deflator"] = np.log(raw["gdp_deflator"])
    transformed["y_growth"] = 400 * transformed["log_real_gdp"].diff()
    transformed["inflation"] = 400 * transformed["log_gdp_deflator"].diff()
    transformed["d_rate_3m"] = transformed["rate_3m"].diff()
    transformed["date_label"] = make_quarter_label(transformed.index)
    transformed.index.name = "Date"
    return transformed


def adf_test(series: pd.Series, label: str, transformation: str, regression: str = "c") -> dict:
    clean = series.dropna()
    stat, p_value, used_lag, n_obs, crit, icbest = adfuller(clean, regression=regression, autolag="AIC")
    return {
        "series": label,
        "transformation": transformation,
        "test": "ADF",
        "specification": {"c": "constant", "ct": "constant + trend", "n": "none"}[regression],
        "statistic": _float(stat),
        "p_value": _float(p_value),
        "used_lag": int(used_lag),
        "n_obs": int(n_obs),
        "critical_1pct": _float(crit["1%"]),
        "critical_5pct": _float(crit["5%"]),
        "critical_10pct": _float(crit["10%"]),
        "decision_5pct": "Reject unit-root H0" if p_value < 0.05 else "Do not reject unit-root H0",
        "conclusion_5pct": "stationary" if p_value < 0.05 else "non-stationary",
    }


def kpss_test(series: pd.Series, label: str, transformation: str, regression: str = "c") -> dict:
    clean = series.dropna()
    try:
        stat, p_value, used_lag, crit = kpss(clean, regression=regression, nlags="auto")
        decision = "Reject stationarity H0" if p_value < 0.05 else "Do not reject stationarity H0"
        conclusion = "non-stationary evidence" if p_value < 0.05 else "stationary evidence"
    except Exception:
        stat, p_value, used_lag, crit, decision, conclusion = np.nan, np.nan, None, {}, "test failed", "test failed"
    return {
        "series": label,
        "transformation": transformation,
        "test": "KPSS",
        "specification": {"c": "constant", "ct": "constant + trend"}[regression],
        "statistic": _float(stat),
        "p_value": _float(p_value),
        "used_lag": None if used_lag is None else int(used_lag),
        "n_obs": int(len(clean)),
        "critical_1pct": _float(crit.get("1%")) if isinstance(crit, dict) else None,
        "critical_5pct": _float(crit.get("5%")) if isinstance(crit, dict) else None,
        "critical_10pct": _float(crit.get("10%")) if isinstance(crit, dict) else None,
        "decision_5pct": decision,
        "conclusion_5pct": conclusion,
    }


def stationarity_tables(raw: pd.DataFrame, transformed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows = []
    raw_specs = [
        ("real_gdp", "Real GDP level"),
        ("gdp_deflator", "GDP deflator level"),
        ("rate_3m", "3-month rate level"),
    ]
    for col, label in raw_specs:
        raw_rows.append(adf_test(raw[col], label, "raw level", "c"))
        raw_rows.append(adf_test(raw[col], label, "raw level", "ct"))
        raw_rows.append(kpss_test(raw[col], label, "raw level", "c"))
        raw_rows.append(kpss_test(raw[col], label, "raw level", "ct"))

    transformed_rows = []
    transformed_specs = [
        ("y_growth", "Real GDP growth", "400 * diff(log real GDP)"),
        ("inflation", "Inflation", "400 * diff(log GDP deflator)"),
        ("rate_3m", "3-month rate level", "rate level sensitivity"),
        ("d_rate_3m", "Change in 3-month rate", "first difference"),
    ]
    for col, label, transformation in transformed_specs:
        transformed_rows.append(adf_test(transformed[col], label, transformation, "c"))
        transformed_rows.append(adf_test(transformed[col], label, transformation, "ct"))
        transformed_rows.append(kpss_test(transformed[col], label, transformation, "c"))
        transformed_rows.append(kpss_test(transformed[col], label, transformation, "ct"))

    raw_df = pd.DataFrame(raw_rows)
    trans_df = pd.DataFrame(transformed_rows)
    save_table(raw_df, "stationarity_raw")
    save_table(trans_df, "stationarity_transformed")
    return raw_df, trans_df


def descriptive_stats(transformed: pd.DataFrame) -> pd.DataFrame:
    cols = ["y_growth", "inflation", "d_rate_3m", "rate_3m"]
    desc = transformed[cols].dropna().describe().T
    stats = pd.DataFrame(
        {
            "variable": desc.index,
            "count": desc["count"],
            "mean": desc["mean"],
            "std": desc["std"],
            "min": desc["min"],
            "median": transformed[cols].dropna().median(),
            "max": desc["max"],
            "skewness": transformed[cols].dropna().skew(),
            "kurtosis": transformed[cols].dropna().kurtosis(),
        }
    ).reset_index(drop=True)
    save_table(stats, "descriptive_stats")
    return stats


def setup_plot(ax, title: str, ylabel: str = "", xlabel: str = "") -> None:
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_basic_plots(raw: pd.DataFrame, transformed: pd.DataFrame) -> dict[str, str]:
    paths: dict[str, str] = {}
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.0), dpi=180, sharex=True)
    raw["real_gdp"].plot(ax=axes[0], color="#1f77b4", linewidth=1.4)
    setup_plot(axes[0], "Australia real GDP level", FRED_SERIES["real_gdp"]["unit"])
    raw["gdp_deflator"].plot(ax=axes[1], color="#d62728", linewidth=1.4)
    setup_plot(axes[1], "Australia GDP deflator", "Index")
    raw["rate_3m"].plot(ax=axes[2], color="#2ca02c", linewidth=1.4)
    setup_plot(axes[2], "Australia 3-month short-term interest rate", "Percent per annum")
    fig.tight_layout()
    path = FIG_DIR / "figure_01_raw_variables.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    paths["raw_variables"] = str(path)

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.0), dpi=180, sharex=True)
    data = transformed.dropna()
    data["y_growth"].plot(ax=axes[0], color="#1f77b4", linewidth=1.2)
    setup_plot(axes[0], "Annualized real GDP growth", "Percent")
    data["inflation"].plot(ax=axes[1], color="#d62728", linewidth=1.2)
    setup_plot(axes[1], "Annualized inflation from GDP deflator", "Percent")
    data["d_rate_3m"].plot(ax=axes[2], color="#2ca02c", linewidth=1.2)
    setup_plot(axes[2], "Quarterly change in 3-month rate", "Percentage points")
    fig.tight_layout()
    path = FIG_DIR / "figure_02_transformed_variables.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    paths["transformed_variables"] = str(path)

    fig, ax_left = plt.subplots(figsize=(9.0, 4.8), dpi=180)
    ax_right = ax_left.twinx()
    ax_left.plot(raw.index, raw["real_gdp"], label="Real GDP", color="#1f77b4", linewidth=1.3)
    ax_right.plot(raw.index, raw["gdp_deflator"], label="GDP deflator", color="#d62728", linewidth=1.3)
    setup_plot(ax_left, "Raw real GDP and GDP deflator for cointegration analysis", FRED_SERIES["real_gdp"]["unit"])
    ax_right.set_ylabel("GDP deflator index (2015=100)", color="#d62728")
    ax_left.legend(loc="upper left", frameon=False)
    ax_right.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    path = FIG_DIR / "figure_07_raw_levels_cointegration.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    paths["raw_levels_cointegration"] = str(path)

    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=180)
    np.log(raw["real_gdp"]).plot(ax=ax, label="log(real GDP)", color="#1f77b4", linewidth=1.3)
    np.log(raw["gdp_deflator"]).plot(ax=ax, label="log(GDP deflator)", color="#d62728", linewidth=1.3)
    setup_plot(ax, "Log-level cointegration robustness check", "Log level")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = FIG_DIR / "figure_07b_log_levels_cointegration.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    paths["log_levels_cointegration_robustness"] = str(path)
    return paths


def forecast_metrics(actual: pd.Series, pred: pd.Series, include_mape: bool = True) -> dict:
    aligned = pd.concat([actual.rename("actual"), pred.rename("pred")], axis=1).dropna()
    err = aligned["actual"] - aligned["pred"]
    row = {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "mean_error": float(np.mean(err)),
        "n_forecasts": int(len(aligned)),
    }
    if include_mape:
        denom = aligned["actual"].replace(0, np.nan)
        row["mape_pct"] = float(np.nanmean(np.abs(err / denom)) * 100)
    return row


def diebold_mariano_test(
    actual: pd.Series,
    forecast_a: pd.Series,
    forecast_b: pd.Series,
    loss: str = "squared_error",
    horizon: int = 1,
) -> dict[str, float | int | str]:
    aligned = pd.concat(
        [
            pd.Series(actual, name="actual"),
            pd.Series(forecast_a, name="forecast_a"),
            pd.Series(forecast_b, name="forecast_b"),
        ],
        axis=1,
    ).dropna()
    n_obs = len(aligned)
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    if n_obs <= horizon + 1:
        raise ValueError("The Diebold-Mariano test needs more observations than horizon + 1.")

    error_a = aligned["actual"] - aligned["forecast_a"]
    error_b = aligned["actual"] - aligned["forecast_b"]
    if loss == "squared_error":
        loss_a = error_a.pow(2)
        loss_b = error_b.pow(2)
    elif loss == "absolute_error":
        loss_a = error_a.abs()
        loss_b = error_b.abs()
    else:
        raise ValueError("loss must be 'squared_error' or 'absolute_error'.")

    differential = (loss_a - loss_b).to_numpy(dtype=float)
    mean_differential = float(differential.mean())
    centered = differential - mean_differential
    long_run_variance = float(np.dot(centered, centered) / n_obs)
    for lag in range(1, horizon):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n_obs)
        long_run_variance += 2.0 * covariance
    if long_run_variance <= 0:
        raise ValueError("The loss differential has zero or negative long-run variance.")

    dm_statistic = mean_differential / math.sqrt(long_run_variance / n_obs)
    small_sample_factor = math.sqrt(
        (n_obs + 1 - 2 * horizon + (horizon * (horizon - 1) / n_obs)) / n_obs
    )
    dm_statistic *= small_sample_factor
    p_value = float(2 * student_t.sf(abs(dm_statistic), df=n_obs - 1))

    return {
        "loss": loss,
        "horizon": horizon,
        "n_forecasts": n_obs,
        "mean_loss_a": float(loss_a.mean()),
        "mean_loss_b": float(loss_b.mean()),
        "mean_loss_differential": mean_differential,
        "dm_statistic": float(dm_statistic),
        "p_value": p_value,
    }


def holm_adjust_pvalues(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("p_values must contain at least one value.")
    if np.any((values < 0) | (values > 1) | ~np.isfinite(values)):
        raise ValueError("p_values must be finite and between 0 and 1.")

    order = np.argsort(values)
    adjusted_sorted = np.empty(len(values), dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(values) - rank) * values[index])
        running_max = max(running_max, candidate)
        adjusted_sorted[rank] = running_max

    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def forecast_comparison_tests(
    model_columns: dict[str, str],
    evaluation_windows: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window_name, window_df in evaluation_windows.items():
        for loss in ["squared_error", "absolute_error"]:
            for (model_a, column_a), (model_b, column_b) in combinations(model_columns.items(), 2):
                result = diebold_mariano_test(
                    window_df["actual_y_growth"],
                    window_df[column_a],
                    window_df[column_b],
                    loss=loss,
                    horizon=1,
                )
                result.update(
                    {
                        "evaluation_window": window_name,
                        "model_a": model_a,
                        "model_b": model_b,
                    }
                )
                rows.append(result)

    tests = pd.DataFrame(rows)
    tests["p_value_holm"] = np.nan
    for _, group_index in tests.groupby(["evaluation_window", "loss"]).groups.items():
        tests.loc[group_index, "p_value_holm"] = holm_adjust_pvalues(
            tests.loc[group_index, "p_value"]
        )
    tests["lower_point_loss"] = np.where(
        tests["mean_loss_differential"] < 0,
        tests["model_a"],
        np.where(tests["mean_loss_differential"] > 0, tests["model_b"], "Tie"),
    )
    tests["conclusion_5pct"] = np.where(
        tests["p_value_holm"] < 0.05,
        "Reject equal accuracy after Holm correction",
        "Do not reject equal accuracy after Holm correction",
    )
    return tests[
        [
            "evaluation_window",
            "loss",
            "model_a",
            "model_b",
            "mean_loss_a",
            "mean_loss_b",
            "mean_loss_differential",
            "dm_statistic",
            "p_value",
            "p_value_holm",
            "lower_point_loss",
            "conclusion_5pct",
            "horizon",
            "n_forecasts",
        ]
    ]


def smoothing_analysis(raw: pd.DataFrame, test_n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    series = raw["real_gdp"].dropna()
    train, test = series.iloc[:-test_n], series.iloc[-test_n:]
    forecasts: dict[str, pd.Series] = {}
    fitted_values: dict[str, pd.Series] = {}
    fitted_models: dict[str, object] = {}
    warnings_list: list[str] = []

    model_runs = [
        ("SES", lambda: SimpleExpSmoothing(train, initialization_method="estimated").fit(optimized=True)),
        ("Holt", lambda: Holt(train, initialization_method="estimated").fit(optimized=True)),
        (
            "Holt-Winters additive",
            lambda: ExponentialSmoothing(
                train,
                trend="add",
                seasonal="add",
                seasonal_periods=4,
                initialization_method="estimated",
            ).fit(optimized=True),
        ),
    ]

    forecasts["Naive last value"] = pd.Series(train.iloc[-1], index=test.index, dtype=float)
    fitted_values["Naive last value"] = train.shift(1)
    fitted_models["Naive last value"] = None

    for name, runner in model_runs:
        try:
            fit = runner()
            fc = fit.forecast(test_n)
            fc.index = test.index
            forecasts[name] = fc
            fitted = pd.Series(fit.fittedvalues, index=train.index).reindex(train.index)
            fitted_values[name] = fitted
            fitted_models[name] = fit
        except Exception as exc:
            warnings_list.append(f"{name} failed: {exc}")

    forecast_df = pd.DataFrame({"actual_real_gdp": test})
    metrics_rows = []
    for name, fc in forecasts.items():
        forecast_df[name] = fc
        oos = forecast_metrics(test, fc, include_mape=True)
        ins = forecast_metrics(train, fitted_values[name], include_mape=True)
        fitted = pd.concat([train.rename("actual"), fitted_values[name].rename("fitted")], axis=1).dropna()
        fit_error = fitted["actual"] - fitted["fitted"]
        metrics_rows.append(
            {
                "model": name,
                "in_sample_rmse": ins["rmse"],
                "in_sample_mae": ins["mae"],
                "in_sample_sse": float(np.sum(fit_error**2)),
                "aic": _float(getattr(fitted_models[name], "aic", None)),
                "oos_rmse": oos["rmse"],
                "oos_mae": oos["mae"],
                "oos_mape_pct": oos["mape_pct"],
                "mean_error": oos["mean_error"],
                "n_forecasts": oos["n_forecasts"],
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)[
        [
            "model",
            "in_sample_rmse",
            "in_sample_mae",
            "in_sample_sse",
            "aic",
            "oos_rmse",
            "oos_mae",
            "oos_mape_pct",
            "mean_error",
            "n_forecasts",
        ]
    ]
    metrics_df = metrics_df.sort_values("oos_rmse").reset_index(drop=True)
    save_table(forecast_df.reset_index(), "smoothing_forecasts")
    save_table(metrics_df, "smoothing_metrics")

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    plot_start = max(0, len(series) - test_n - 20)
    series.iloc[plot_start:].plot(ax=ax, color="#222222", linewidth=1.5, label="Actual real GDP")
    for name, fc in forecasts.items():
        fc.plot(ax=ax, linewidth=1.2, linestyle="--", label=name)
    setup_plot(ax, "Real GDP smoothing forecasts, last 20 quarters", FRED_SERIES["real_gdp"]["unit"])
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "figure_03_smoothing_forecasts.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return metrics_df, forecast_df, {"smoothing_forecasts": str(path), "warnings": "; ".join(warnings_list)}


def choose_var_lag(data: pd.DataFrame, maxlags: int = 8) -> tuple[int, pd.DataFrame, dict]:
    selected = VAR(data).select_order(maxlags=maxlags)
    selected_orders = {key: int(val) if val is not None else None for key, val in selected.selected_orders.items()}
    rows = []
    for lag in range(1, maxlags + 1):
        try:
            res = VAR(data).fit(lag)
            try:
                whiteness_p = _float(res.test_whiteness(nlags=max(12, lag + 2)).pvalue)
            except Exception:
                whiteness_p = None
            rows.append(
                {
                    "lag": lag,
                    "aic": _float(res.aic),
                    "bic": _float(res.bic),
                    "hqic": _float(res.hqic),
                    "fpe": _float(res.fpe),
                    "stable": bool(res.is_stable(verbose=False)),
                    "whiteness_pvalue": whiteness_p,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "lag": lag,
                    "aic": None,
                    "bic": None,
                    "hqic": None,
                    "fpe": None,
                    "stable": False,
                    "whiteness_pvalue": None,
                    "error": str(exc),
                }
            )
    diag_df = pd.DataFrame(rows)

    aic_lag = selected_orders.get("aic") or selected_orders.get("fpe") or selected_orders.get("hqic") or 1
    bic_lag = selected_orders.get("bic") or 1
    chosen_lag = max(1, int(aic_lag))

    # Prefer BIC parsimony when it passes diagnostics; otherwise use the lowest-AIC valid lag.
    bic_row = diag_df.loc[diag_df["lag"] == int(bic_lag)]
    if (
        not bic_row.empty
        and bool(bic_row.iloc[0]["stable"])
        and (bic_row.iloc[0]["whiteness_pvalue"] is not None)
        and float(bic_row.iloc[0]["whiteness_pvalue"]) >= 0.05
    ):
        chosen_lag = int(bic_lag)
        return chosen_lag, diag_df, selected_orders

    valid = diag_df[(diag_df["stable"] == True) & (diag_df["whiteness_pvalue"].fillna(0) >= 0.05)]
    if not valid.empty:
        chosen_lag = int(valid.sort_values(["aic", "lag"]).iloc[0]["lag"])
    else:
        chosen_row = diag_df.loc[diag_df["lag"] == chosen_lag]
        if chosen_row.empty or not bool(chosen_row.iloc[0]["stable"]):
            chosen_lag = max(1, int(bic_lag))

    return chosen_lag, diag_df, selected_orders


def fit_var_models(transformed: pd.DataFrame) -> tuple[dict, dict[str, str]]:
    results: dict = {"specifications": {}, "robustness": {}}
    figure_paths: dict[str, str] = {}
    estimation_data = transformed.dropna(subset=["y_growth", "inflation", "d_rate_3m", "rate_3m"]).copy()
    samples = {
        "full": estimation_data,
        "post_1984": estimation_data.loc["1984-01-01":],
        "post_1993": estimation_data.loc["1993-01-01":],
    }

    for sample_name, sample_data in samples.items():
        for spec in VAR_SPECS:
            spec_data = sample_data[["inflation", "y_growth", spec.rate_col]].dropna()
            if len(spec_data) < 60:
                continue
            chosen_lag, lag_diag, selected_orders = choose_var_lag(spec_data, maxlags=min(8, max(2, len(spec_data) // 12)))
            save_table(lag_diag.assign(sample=sample_name, specification=spec.name), f"var_lag_diagnostics_{sample_name}_{spec.name}")
            sample_key = f"{sample_name}_{spec.name}"
            results["specifications"][sample_key] = {
                "sample": sample_name,
                "specification": spec.name,
                "rate_col": spec.rate_col,
                "preferred": spec.preferred,
                "interpretation": spec.interpretation,
                "n_obs": int(len(spec_data)),
                "start": spec_data.index.min().strftime("%Y-%m-%d"),
                "end": spec_data.index.max().strftime("%Y-%m-%d"),
                "selected_orders": selected_orders,
                "chosen_lag": int(chosen_lag),
                "lag_diagnostics_csv": str(TABLE_DIR / f"var_lag_diagnostics_{sample_name}_{spec.name}.csv"),
                "orders": {},
            }

            for order_name, order in [("order_pi_y_r", spec.order_1), ("order_y_pi_r", spec.order_2)]:
                ordered = spec_data[list(order)].dropna()
                res = VAR(ordered).fit(chosen_lag)
                try:
                    whiteness = res.test_whiteness(nlags=max(12, chosen_lag + 2))
                    whiteness_p = _float(whiteness.pvalue)
                except Exception:
                    whiteness_p = None
                try:
                    normality = res.test_normality()
                    normality_p = _float(normality.pvalue)
                except Exception:
                    normality_p = None

                order_result = {
                    "order": list(order),
                    "lag": int(chosen_lag),
                    "aic": _float(res.aic),
                    "bic": _float(res.bic),
                    "hqic": _float(res.hqic),
                    "fpe": _float(res.fpe),
                    "det_omega": _float(np.linalg.det(res.sigma_u_mle)),
                    "stable": bool(res.is_stable(verbose=False)),
                    "whiteness_pvalue": whiteness_p,
                    "normality_pvalue": normality_p,
                    "equation_fit": [],
                    "granger": [],
                    "fevd_selected": [],
                    "coefs_csv": "",
                }

                # Equation fit summary
                for eq_name in order:
                    actual = ordered[eq_name].iloc[chosen_lag:]
                    resid = res.resid[eq_name]
                    ssr = float(np.sum(np.asarray(resid) ** 2))
                    tss = float(np.sum((np.asarray(actual) - np.asarray(actual).mean()) ** 2))
                    rsq = 1.0 - ssr / tss if tss != 0 else np.nan
                    nobs = int(res.nobs)
                    n_params = int(res.params.shape[0])
                    adj_rsq = 1.0 - (1.0 - rsq) * (nobs - 1) / (nobs - n_params) if nobs > n_params else np.nan
                    order_result["equation_fit"].append(
                        {
                            "equation": eq_name,
                            "rsquared": _float(rsq),
                            "adj_rsquared": _float(adj_rsq),
                            "f_pvalue": None,
                            "nobs": nobs,
                        }
                    )

                # Compact coefficient table for audit.
                coef_rows = []
                for eq_name in order:
                    for param_name, value in res.params[eq_name].items():
                        coef_rows.append(
                            {
                                "equation": eq_name,
                                "parameter": param_name,
                                "coef": _float(value),
                                "std_err": _float(res.stderr[eq_name][param_name]),
                                "t_stat": _float(res.tvalues[eq_name][param_name]),
                                "p_value": _float(res.pvalues[eq_name][param_name]),
                            }
                        )
                coef_df = pd.DataFrame(coef_rows)
                coef_name = f"var_coefficients_{sample_name}_{spec.name}_{order_name}"
                save_table(coef_df, coef_name)
                order_result["coefs_csv"] = str(TABLE_DIR / f"{coef_name}.csv")

                # Granger causality tests.
                gc_rows = []
                for caused in order:
                    for causing in order:
                        if caused == causing:
                            continue
                        try:
                            gc = res.test_causality(caused, [causing], kind="wald")
                            gc_rows.append(
                                {
                                    "sample": sample_name,
                                    "specification": spec.name,
                                    "order_name": order_name,
                                    "caused": caused,
                                    "causing": causing,
                                    "test_statistic": _float(gc.test_statistic),
                                    "p_value": _float(gc.pvalue),
                                    "df": str(gc.df),
                                    "decision_5pct": "Reject H0" if gc.pvalue < 0.05 else "Do not reject H0",
                                }
                            )
                        except Exception as exc:
                            gc_rows.append(
                                {
                                    "sample": sample_name,
                                    "specification": spec.name,
                                    "order_name": order_name,
                                    "caused": caused,
                                    "causing": causing,
                                    "error": str(exc),
                                }
                            )
                    others = [var for var in order if var != caused]
                    try:
                        gc = res.test_causality(caused, others, kind="wald")
                        gc_rows.append(
                            {
                                "sample": sample_name,
                                "specification": spec.name,
                                "order_name": order_name,
                                "caused": caused,
                                "causing": "all other variables",
                                "test_statistic": _float(gc.test_statistic),
                                "p_value": _float(gc.pvalue),
                                "df": str(gc.df),
                                "decision_5pct": "Reject H0" if gc.pvalue < 0.05 else "Do not reject H0",
                            }
                        )
                    except Exception as exc:
                        gc_rows.append(
                            {
                                "sample": sample_name,
                                "specification": spec.name,
                                "order_name": order_name,
                                "caused": caused,
                                "causing": "all other variables",
                                "error": str(exc),
                            }
                        )
                gc_df = pd.DataFrame(gc_rows)
                gc_name = f"var_granger_{sample_name}_{spec.name}_{order_name}"
                save_table(gc_df, gc_name)
                order_result["granger"] = gc_rows
                order_result["granger_csv"] = str(TABLE_DIR / f"{gc_name}.csv")

                # IRF plots for main full-sample specifications only, plus post-1993 preferred.
                if sample_name == "full" or (sample_name in {"post_1984", "post_1993"} and spec.preferred):
                    irf = res.irf(20)
                    fig = irf.plot(orth=True, stderr_type="asym")
                    fig.set_size_inches(11.0, 9.0)
                    fig.suptitle(
                        f"Orthogonalized IRFs: {sample_name}, {spec.name}, {order_name}",
                        fontsize=12,
                        fontweight="bold",
                        y=0.995,
                    )
                    fig.tight_layout()
                    path = FIG_DIR / f"irf_grid_{sample_name}_{spec.name}_{order_name}.png"
                    fig.savefig(path, bbox_inches="tight", dpi=180)
                    plt.close(fig)
                    figure_paths[f"irf_grid_{sample_name}_{spec.name}_{order_name}"] = str(path)

                    # Focused monetary-policy shock plot.
                    impulse = spec.rate_col
                    irfs = irf.orth_irfs
                    horizon = np.arange(irfs.shape[0])
                    fig, axes = plt.subplots(3, 1, figsize=(8.8, 7.4), dpi=180, sharex=True)
                    for ax, response in zip(axes, order):
                        response_idx = list(order).index(response)
                        impulse_idx = list(order).index(impulse)
                        ax.plot(horizon, irfs[:, response_idx, impulse_idx], color="#1f77b4", linewidth=1.4)
                        ax.axhline(0, color="#444444", linewidth=0.8, linestyle="--")
                        setup_plot(ax, f"Response of {response} to a shock in {impulse}", "")
                    axes[-1].set_xlabel("Quarters after shock")
                    fig.suptitle(
                        f"Monetary-policy shock IRFs: {sample_name}, {spec.name}, {order_name}",
                        fontsize=12,
                        fontweight="bold",
                    )
                    fig.tight_layout()
                    path = FIG_DIR / f"irf_policy_shock_{sample_name}_{spec.name}_{order_name}.png"
                    fig.savefig(path, bbox_inches="tight")
                    plt.close(fig)
                    figure_paths[f"irf_policy_shock_{sample_name}_{spec.name}_{order_name}"] = str(path)

                # FEVD.
                fevd = res.fevd(20)
                fevd_array = fevd.decomp
                selected_horizons = [1, 4, 8, 12, 20]
                fevd_rows = []
                for response_idx, response in enumerate(order):
                    for horizon in selected_horizons:
                        row = {
                            "sample": sample_name,
                            "specification": spec.name,
                            "order_name": order_name,
                            "response": response,
                            "horizon": horizon,
                        }
                        for impulse_idx, impulse in enumerate(order):
                            row[f"share_due_to_{impulse}"] = _float(fevd_array[response_idx, horizon - 1, impulse_idx])
                        fevd_rows.append(row)
                fevd_df = pd.DataFrame(fevd_rows)
                fevd_name = f"var_fevd_{sample_name}_{spec.name}_{order_name}"
                save_table(fevd_df, fevd_name)
                order_result["fevd_selected"] = fevd_rows
                order_result["fevd_csv"] = str(TABLE_DIR / f"{fevd_name}.csv")

                results["specifications"][sample_key]["orders"][order_name] = order_result

    return results, figure_paths


def recursive_forecast_comparison(
    transformed: pd.DataFrame,
    test_n: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    data = transformed.dropna(subset=["y_growth", "inflation", "d_rate_3m"])[
        ["inflation", "y_growth", "d_rate_3m"]
    ].copy()
    preferred_order = ["inflation", "y_growth", "d_rate_3m"]
    start = len(data) - test_n
    initial_train = data.iloc[:start]
    chosen_lag, _, selected_orders = choose_var_lag(initial_train, maxlags=8)
    rows = []
    for i in range(start, len(data)):
        train = data.iloc[:i]
        actual = float(data.iloc[i]["y_growth"])
        forecast_date = data.index[i]
        var_res = VAR(train[preferred_order]).fit(chosen_lag)
        var_pred = float(var_res.forecast(train[preferred_order].values[-chosen_lag:], steps=1)[0][1])
        ar_res = AutoReg(train["y_growth"], lags=4, old_names=False).fit()
        ar_pred = float(ar_res.forecast(1).iloc[0])
        naive_pred = float(train["y_growth"].iloc[-1])
        mean_pred = float(train["y_growth"].mean())
        rows.append(
            {
                "Date": forecast_date,
                "actual_y_growth": actual,
                "VAR_forecast": var_pred,
                "AR4_forecast": ar_pred,
                "naive_forecast": naive_pred,
                "historical_mean_forecast": mean_pred,
                "VAR_error": actual - var_pred,
                "AR4_error": actual - ar_pred,
                "naive_error": actual - naive_pred,
                "historical_mean_error": actual - mean_pred,
            }
        )
    fc_df = pd.DataFrame(rows).set_index("Date")
    mase_scale = float(initial_train["y_growth"].diff().abs().dropna().mean())
    metrics_rows = []
    model_columns = {
        "VAR": "VAR_forecast",
        "AR(4)": "AR4_forecast",
        "Naive last value": "naive_forecast",
        "Historical mean": "historical_mean_forecast",
    }
    evaluation_windows = {
        "Full holdout (2020Q2-2025Q1)": fc_df,
        "Stability window (2022Q1-2025Q1)": fc_df.loc["2022-01-01":],
    }
    for window_name, window_df in evaluation_windows.items():
        for model, pred_col in model_columns.items():
            row = forecast_metrics(window_df["actual_y_growth"], window_df[pred_col], include_mape=False)
            row["model"] = model
            row["evaluation_window"] = window_name
            row["mase"] = row["mae"] / mase_scale if mase_scale > 0 else np.nan
            metrics_rows.append(row)
    metrics_df = pd.DataFrame(metrics_rows)[
        ["evaluation_window", "model", "rmse", "mae", "mase", "mean_error", "n_forecasts"]
    ]
    save_table(fc_df.reset_index(), "forecast_model_predictions")
    save_table(metrics_df, "forecast_model_metrics")
    dm_tests = forecast_comparison_tests(model_columns, evaluation_windows)
    save_table(dm_tests, "forecast_dm_tests")

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    plot_data = pd.concat(
        [
            data["y_growth"].iloc[start - 12 : start].rename("history"),
            fc_df["actual_y_growth"].rename("actual"),
            fc_df["VAR_forecast"].rename("VAR"),
            fc_df["AR4_forecast"].rename("AR(4)"),
            fc_df["naive_forecast"].rename("Naive last value"),
        ],
        axis=1,
    )
    plot_data["history"].plot(ax=ax, color="#888888", linewidth=1.1, label="History")
    fc_df["actual_y_growth"].plot(ax=ax, color="#222222", linewidth=1.8, label="Actual")
    fc_df["VAR_forecast"].plot(ax=ax, color="#1f77b4", linewidth=1.4, linestyle="--", label="VAR")
    fc_df["AR4_forecast"].plot(ax=ax, color="#d62728", linewidth=1.4, linestyle="--", label="AR(4)")
    fc_df["naive_forecast"].plot(ax=ax, color="#2ca02c", linewidth=1.1, linestyle=":", label="Naive last value")
    setup_plot(ax, "Recursive one-step forecasts of real GDP growth", "Annualized percent")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "figure_06_forecast_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return metrics_df, fc_df, dm_tests, str(path)


def post_1984_stationarity(transformed: pd.DataFrame) -> pd.DataFrame:
    sample = transformed.loc["1984-01-01":].dropna(subset=["y_growth", "inflation", "d_rate_3m"])
    rows = []
    for col, label, transformation in [
        ("y_growth", "Real GDP growth", "400 * diff(log real GDP)"),
        ("inflation", "Inflation", "400 * diff(log GDP deflator)"),
        ("d_rate_3m", "Change in 3-month rate", "first difference"),
    ]:
        rows.append(adf_test(sample[col], label, transformation, "c"))
        rows.append(kpss_test(sample[col], label, transformation, "c"))
    result = pd.DataFrame(rows)
    save_table(result, "stationarity_post_1984")
    return result


def ordering_comparison(var_results: dict) -> pd.DataFrame:
    full = var_results["specifications"]["full_delta_rate"]["orders"]
    first = pd.DataFrame(full["order_pi_y_r"]["granger"])
    second = pd.DataFrame(full["order_y_pi_r"]["granger"])
    rows = []
    for _, row in first[first["causing"] != "all other variables"].iterrows():
        match = second[(second["caused"] == row["caused"]) & (second["causing"] == row["causing"])]
        second_p = None if match.empty else _float(match.iloc[0]["p_value"])
        rows.append(
            {
                "statistic": "Pairwise Granger p-value",
                "relationship": f"{row['causing']} -> {row['caused']}",
                "order_pi_y_drate": _float(row["p_value"]),
                "order_y_pi_drate": second_p,
                "interpretation": "Invariant to ordering because the reduced-form lag structure is only permuted.",
            }
        )

    for horizon in [4, 8, 20]:
        first_fevd = pd.DataFrame(full["order_pi_y_r"]["fevd_selected"])
        second_fevd = pd.DataFrame(full["order_y_pi_r"]["fevd_selected"])
        for response in ["inflation", "y_growth"]:
            a = first_fevd[(first_fevd["response"] == response) & (first_fevd["horizon"] == horizon)].iloc[0]
            b = second_fevd[(second_fevd["response"] == response) & (second_fevd["horizon"] == horizon)].iloc[0]
            for impulse in ["inflation", "y_growth", "d_rate_3m"]:
                rows.append(
                    {
                        "statistic": f"FEVD share at {horizon} quarters",
                        "relationship": f"{impulse} shock -> {response}",
                        "order_pi_y_drate": _float(a[f"share_due_to_{impulse}"]),
                        "order_y_pi_drate": _float(b[f"share_due_to_{impulse}"]),
                        "interpretation": "Ordering-sensitive orthogonal decomposition; compare the two shares directly.",
                    }
                )
    result = pd.DataFrame(rows)
    save_table(result, "var_ordering_comparison_full_delta_rate")
    return result


def cointegration_analysis(raw: pd.DataFrame) -> tuple[dict, dict[str, str]]:
    raw_levels = raw[["real_gdp", "gdp_deflator"]].dropna().copy()
    log_levels = np.log(raw_levels).rename(
        columns={"real_gdp": "log_real_gdp", "gdp_deflator": "log_gdp_deflator"}
    )
    variants = [
        (
            "Raw levels (assignment specification)",
            raw_levels,
            [("gdp_deflator", "real_gdp"), ("real_gdp", "gdp_deflator")],
        ),
        (
            "Log levels (robustness check)",
            log_levels,
            [("log_gdp_deflator", "log_real_gdp"), ("log_real_gdp", "log_gdp_deflator")],
        ),
    ]

    eg_rows: list[dict] = []
    residual_rows: list[dict] = []
    residual_paths: dict[str, str] = {}
    joh_rows: list[dict] = []
    selected_orders_by_scale: dict[str, dict] = {}
    selected_kdiff_by_scale: dict[str, int] = {}

    for scale, levels, directions in variants:
        for dep, reg in directions:
            for trend in ["c", "ct"]:
                stat, p_value, crit = coint(levels[dep], levels[reg], trend=trend, autolag="aic")
                eg_rows.append(
                    {
                        "scale": scale,
                        "dependent": dep,
                        "regressor": reg,
                        "trend": "constant" if trend == "c" else "constant + trend",
                        "statistic": _float(stat),
                        "p_value": _float(p_value),
                        "critical_1pct": _float(crit[0]),
                        "critical_5pct": _float(crit[1]),
                        "critical_10pct": _float(crit[2]),
                        "decision_5pct": "Reject no-cointegration H0" if p_value < 0.05 else "Do not reject no-cointegration H0",
                    }
                )

        # The report's residual plot follows the raw-level assignment specification.
        if scale == "Raw levels (assignment specification)":
            dep, reg = directions[0]
            model = sm.OLS(levels[dep], sm.add_constant(levels[reg])).fit()
            resid = model.resid
            adf = adfuller(resid, regression="n", autolag="AIC")
            residual_rows.append(
                {
                    "scale": scale,
                    "dependent": dep,
                    "regressor": reg,
                    "const": _float(model.params["const"]),
                    "beta": _float(model.params[reg]),
                    "r_squared": _float(model.rsquared),
                    "residual_adf_statistic_no_const": _float(adf[0]),
                    "residual_adf_p_value_no_const": _float(adf[1]),
                    "residual_adf_lag": int(adf[2]),
                    "inference_note": "Use Engle-Granger critical values and p-values above for cointegration inference.",
                }
            )
            fig, ax = plt.subplots(figsize=(9.0, 4.5), dpi=180)
            resid.plot(ax=ax, color="#2ca02c", linewidth=1.1)
            ax.axhline(0, color="#444444", linestyle="--", linewidth=0.8)
            setup_plot(ax, "Residuals: GDP deflator level on real GDP level", "GDP deflator index residual")
            fig.tight_layout()
            path = FIG_DIR / "cointegration_residual_raw_gdp_deflator_on_real_gdp.png"
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            residual_paths["raw_gdp_deflator_on_real_gdp"] = str(path)

        try:
            vec_order = vecm_select_order(levels, maxlags=8, deterministic="co")
            selected_orders = {k: int(v) if v is not None else None for k, v in vec_order.selected_orders.items()}
            selected_kdiff = int(selected_orders.get("bic") or 1)
        except Exception:
            selected_orders = {}
            selected_kdiff = 1
        selected_orders_by_scale[scale] = selected_orders
        selected_kdiff_by_scale[scale] = selected_kdiff

        for det_order, det_label in [(-1, "none"), (0, "constant"), (1, "linear trend")]:
            for kdiff in sorted(set([0, selected_kdiff, 1, 2, 4])):
                try:
                    joh = coint_johansen(levels, det_order=det_order, k_ar_diff=kdiff)
                    for rank_idx, h0 in enumerate(["rank = 0", "rank <= 1"]):
                        trace_reject = joh.lr1[rank_idx] > joh.cvt[rank_idx, 1]
                        max_reject = joh.lr2[rank_idx] > joh.cvm[rank_idx, 1]
                        joh_rows.append(
                            {
                                "scale": scale,
                                "deterministic": det_label,
                                "det_order": det_order,
                                "k_ar_diff": kdiff,
                                "h0": h0,
                                "trace_stat": _float(joh.lr1[rank_idx]),
                                "trace_5pct_cv": _float(joh.cvt[rank_idx, 1]),
                                "trace_decision_5pct": "Reject H0" if trace_reject else "Do not reject H0",
                                "max_eigen_stat": _float(joh.lr2[rank_idx]),
                                "max_eigen_5pct_cv": _float(joh.cvm[rank_idx, 1]),
                                "max_eigen_decision_5pct": "Reject H0" if max_reject else "Do not reject H0",
                                "selected_by_bic": bool(kdiff == selected_kdiff and det_order == 0),
                            }
                        )
                except Exception as exc:
                    joh_rows.append(
                        {
                            "scale": scale,
                            "deterministic": det_label,
                            "det_order": det_order,
                            "k_ar_diff": kdiff,
                            "h0": "test failed",
                            "error": str(exc),
                        }
                    )

    eg_df = pd.DataFrame(eg_rows)
    residual_df = pd.DataFrame(residual_rows)
    joh_df = pd.DataFrame(joh_rows)
    save_table(eg_df, "cointegration_engle_granger")
    save_table(residual_df, "cointegration_residual_adf")
    save_table(joh_df, "cointegration_johansen")

    primary_scale = "Raw levels (assignment specification)"
    primary_eg = eg_df[eg_df["scale"] == primary_scale]
    primary_joh = joh_df[
        (joh_df["scale"] == primary_scale)
        & (joh_df["selected_by_bic"] == True)
        & (joh_df["h0"] == "rank = 0")
        & (joh_df["trace_decision_5pct"] == "Reject H0")
    ]
    eg_reject_count = int((primary_eg["decision_5pct"] == "Reject no-cointegration H0").sum())
    robust_cointegration = bool(eg_reject_count >= 2 and not primary_joh.empty)

    conclusion = (
        "Robust raw-level cointegration evidence is found; estimate VECM."
        if robust_cointegration
        else "No raw-level cointegration evidence; do not estimate VECM."
    )

    return (
        {
            "sample_start": raw_levels.index.min().strftime("%Y-%m-%d"),
            "sample_end": raw_levels.index.max().strftime("%Y-%m-%d"),
            "n_obs": int(len(raw_levels)),
            "primary_scale": primary_scale,
            "engle_granger": eg_rows,
            "residual_adf": residual_rows,
            "johansen": joh_rows,
            "vecm_lag_selected_orders": selected_orders_by_scale,
            "selected_k_ar_diff_bic": selected_kdiff_by_scale[primary_scale],
            "robust_cointegration": robust_cointegration,
            "conclusion": conclusion,
        },
        residual_paths,
    )


def make_report_markdown(results: dict) -> Path:
    report_path = REPORT_DIR / "analysis_summary.md"
    smoothing_best = min(results["smoothing_metrics"], key=lambda row: row["oos_rmse"])
    forecast_metrics = [
        row for row in results["forecast_metrics"]
        if row["evaluation_window"] == "Full holdout (2020Q2-2025Q1)"
    ]
    stability_metrics = [
        row for row in results["forecast_metrics"]
        if row["evaluation_window"] == "Stability window (2022Q1-2025Q1)"
    ]
    var_rmse = next(row["rmse"] for row in forecast_metrics if row["model"] == "VAR")
    ar_rmse = next(row["rmse"] for row in forecast_metrics if row["model"] == "AR(4)")
    stable_var_rmse = next(row["rmse"] for row in stability_metrics if row["model"] == "VAR")
    stable_ar_rmse = next(row["rmse"] for row in stability_metrics if row["model"] == "AR(4)")
    dm_tests = results["forecast_dm_tests"]
    dm_significant = sum(row["p_value_holm"] < 0.05 for row in dm_tests)
    cointegration = results["cointegration"]["conclusion"]
    main_spec = results["var"]["specifications"]["full_delta_rate"]
    main_lag = main_spec["chosen_lag"]

    lines = [
        "# Australian Macroeconomic VAR and Forecasting",
        "",
        f"Author: {STUDENT}",
        f"Download date: {DOWNLOAD_DATE}",
        "",
        "## Executive Summary",
        "",
        (
            "This project studies Australian real GDP growth, inflation, and the short-term interest rate using quarterly data. "
            "The raw data are transformed manually into annualized real GDP growth, annualized inflation, and, where needed, "
            "the quarterly change in the short-term interest rate."
        ),
        "",
        f"The preferred full-sample stationary VAR uses `Delta r_t` and lag {main_lag}. A level-rate `r_t` VAR is also estimated as a sensitivity check.",
        f"The smoothing comparison selects {smoothing_best['model']} as the best model by out-of-sample RMSE for the last 20 quarters.",
        f"In the recursive forecast comparison, VAR RMSE is {var_rmse:.3f} and AR(4) RMSE is {ar_rmse:.3f}; the performance difference is modest.",
        f"The full holdout begins with the COVID-19 contraction. In the 2022Q1-2025Q1 stability window, VAR RMSE is {stable_var_rmse:.3f} and AR(4) RMSE is {stable_ar_rmse:.3f}; this sensitivity result is descriptive and uses only 13 forecasts.",
        f"Pairwise Diebold-Mariano tests find {dm_significant} significant loss differences at 5% after Holm correction across 24 window-loss-model comparisons; the short windows have limited power.",
        f"Cointegration conclusion: {cointegration}",
        "",
        "## Analysis Coverage",
        "",
        "1. Stationarity analysis is implemented with ADF and KPSS tests for raw and transformed variables.",
        "2. Smoothing analysis compares SES, Holt, Holt-Winters, and a naive last-value benchmark on real GDP.",
        "3. VAR ordering and recursive identification are discussed for both required orderings.",
        "4. VAR estimation includes Granger causality, IRFs, and FEVD for both orderings and both interest-rate specifications.",
        "5. Forecasting compares the selected VAR with AR(4), naive last-value, and historical-mean benchmarks for real GDP growth.",
        "6. Pairwise Diebold-Mariano tests compare forecast accuracy under squared and absolute loss with Holm correction.",
        "7. Cointegration between raw price index and real GDP is tested with Engle-Granger and Johansen methods.",
        "8. VECM is conditional: it is not estimated unless cointegration is robust.",
        "",
        "## Methodological Notes",
        "",
        (
            "The full sample is used to satisfy the longest-sample instruction. Because Australian inflation and interest-rate dynamics "
            "change across monetary regimes, post-1984 and post-1993 robustness samples are also generated."
        ),
        "",
        (
            "The original course specification denotes the monetary-policy variable as `r_t`. In the full sample, the short-term rate level is not stationary, "
            "so the preferred stationary VAR uses `Delta r_t`. The level `r_t` model is reported as sensitivity evidence."
        ),
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_quality_review(results: dict) -> pd.DataFrame:
    rows = []

    def add(item: str, status: str, note: str) -> None:
        rows.append({"item": item, "status": status, "note": note})

    raw_tests = pd.DataFrame(results["stationarity_raw"])
    trans_tests = pd.DataFrame(results["stationarity_transformed"])
    rate_adf = trans_tests[
        (trans_tests["series"] == "3-month rate level")
        & (trans_tests["test"] == "ADF")
        & (trans_tests["specification"] == "constant")
    ]
    d_rate_adf = trans_tests[
        (trans_tests["series"] == "Change in 3-month rate")
        & (trans_tests["test"] == "ADF")
        & (trans_tests["specification"] == "constant")
    ]
    if not rate_adf.empty and not d_rate_adf.empty:
        if rate_adf.iloc[0]["p_value"] > 0.05 and d_rate_adf.iloc[0]["p_value"] < 0.05:
            add("Interest-rate transformation", "PASS", "Rate level is non-stationary while first difference is stationary.")
        else:
            add("Interest-rate transformation", "CHECK", "Review rate stationarity before final wording.")

    inflation_adf = trans_tests[
        (trans_tests["series"] == "Inflation")
        & (trans_tests["test"] == "ADF")
        & (trans_tests["specification"] == "constant")
    ]
    inflation_kpss = trans_tests[
        (trans_tests["series"] == "Inflation")
        & (trans_tests["test"] == "KPSS")
        & (trans_tests["specification"] == "constant")
    ]
    if not inflation_adf.empty and not inflation_kpss.empty:
        if inflation_adf.iloc[0]["p_value"] < 0.05 and inflation_kpss.iloc[0]["p_value"] < 0.05:
            add(
                "Inflation stationarity",
                "CAUTION",
                "Full-sample ADF and KPSS conflict; report post-1984 robustness before drawing policy conclusions.",
            )

    main = results["var"]["specifications"].get("full_delta_rate", {})
    if main:
        chosen = main.get("chosen_lag")
        order = main["orders"].get("order_pi_y_r", {})
        if order.get("stable"):
            add("Preferred VAR stability", "PASS", f"Preferred full-sample Delta-rate VAR({chosen}) is stable.")
        else:
            add("Preferred VAR stability", "CHECK", "Preferred VAR may not satisfy stability.")
        white = order.get("whiteness_pvalue")
        if white is not None and white < 0.05:
            add("Preferred VAR residual autocorrelation", "WARNING", f"Whiteness p-value is {white:.4f}; discuss residual autocorrelation.")
        else:
            add("Preferred VAR residual autocorrelation", "PASS", "No strong residual autocorrelation warning in preferred order.")

    coint_result = results["cointegration"]
    if not coint_result["robust_cointegration"]:
        add("VECM condition", "PASS", "Cointegration is not robust, so VECM should not be estimated.")
    else:
        add("VECM condition", "CHECK", "Cointegration appears robust; estimate and interpret VECM.")

    forecast_metrics = pd.DataFrame(results["forecast_metrics"])
    required_forecasts = {"VAR", "AR(4)", "Naive last value", "Historical mean"}
    if required_forecasts.issubset(set(forecast_metrics["model"])):
        add("Forecast comparison", "PASS", "All models use the same expanding-window forecast origins.")
    else:
        add("Forecast comparison", "CHECK", "One or more forecast benchmarks are missing.")

    dm_tests = pd.DataFrame(results.get("forecast_dm_tests", []))
    expected_dm_columns = {
        "evaluation_window",
        "loss",
        "model_a",
        "model_b",
        "p_value",
        "p_value_holm",
        "n_forecasts",
    }
    dm_values_valid = (
        not dm_tests.empty
        and expected_dm_columns.issubset(dm_tests.columns)
        and len(dm_tests) == 24
        and dm_tests[["p_value", "p_value_holm"]].apply(
            lambda column: column.between(0, 1).all()
        ).all()
    )
    if dm_values_valid:
        add(
            "Forecast accuracy inference",
            "PASS",
            "All 24 pairwise Diebold-Mariano comparisons have valid raw and Holm-adjusted p-values.",
        )
        if int(dm_tests["n_forecasts"].min()) < 30:
            add(
                "Forecast test power",
                "CAUTION",
                "The shortest Diebold-Mariano window has fewer than 30 forecasts; non-rejection is not evidence of equivalent accuracy.",
            )
    else:
        add(
            "Forecast accuracy inference",
            "CHECK",
            "Expected 24 valid Diebold-Mariano comparisons with Holm-adjusted p-values.",
        )

    smoothing_models = {row["model"] for row in results["smoothing_metrics"]}
    if {"SES", "Holt", "Holt-Winters additive", "Naive last value"}.issubset(smoothing_models):
        add("Smoothing methods", "PASS", "Smoothing models and the naive benchmark are all estimated.")
    else:
        add("Smoothing methods", "CHECK", "One smoothing model failed; discuss in report if still unresolved.")

    review_df = pd.DataFrame(rows)
    save_table(review_df, "quality_review")
    return review_df


def main() -> None:
    raw = download_raw_data()
    transformed = transform_data(raw)
    estimation_transformed = transformed.dropna(subset=["y_growth", "inflation", "d_rate_3m", "rate_3m"]).copy()

    raw.reset_index().to_csv(DATA_DIR / "raw_data_aligned.csv", index=False)
    transformed.reset_index().to_csv(DATA_DIR / "transformed_data.csv", index=False)
    estimation_transformed.reset_index().to_csv(DATA_DIR / "estimation_data.csv", index=False)

    metadata_rows = []
    for name, info in FRED_SERIES.items():
        s = raw[name].dropna()
        metadata_rows.append(
            {
                "variable": name,
                "label": info["label"],
                "fred_id": info["fred_id"],
                "unit": info["unit"],
                "source": info["source"],
                "start": s.index.min().strftime("%Y-%m-%d"),
                "end": s.index.max().strftime("%Y-%m-%d"),
                "observations": int(len(s)),
            }
        )
    metadata_df = pd.DataFrame(metadata_rows)
    save_table(metadata_df, "data_sources")

    raw_stationarity, transformed_stationarity = stationarity_tables(raw, transformed)
    post_1984_tests = post_1984_stationarity(transformed)
    desc_stats = descriptive_stats(transformed)
    figure_paths = make_basic_plots(raw, transformed)
    smoothing_metrics, smoothing_forecasts, smoothing_figs = smoothing_analysis(raw)
    figure_paths.update({k: v for k, v in smoothing_figs.items() if k != "warnings"})
    var_results, var_figures = fit_var_models(transformed)
    figure_paths.update(var_figures)
    ordering_results = ordering_comparison(var_results)
    forecast_metrics, forecast_df, forecast_dm_tests, forecast_figure = recursive_forecast_comparison(
        transformed
    )
    figure_paths["forecast_model_comparison"] = forecast_figure
    cointegration_results, cointegration_figures = cointegration_analysis(raw)
    figure_paths.update(cointegration_figures)

    results = {
        "metadata": {
            "student": STUDENT,
            "country": COUNTRY,
            "download_date": DOWNLOAD_DATE,
            "fred_csv_url": FRED_CSV_URL,
            "raw_sample_start": raw.index.min().strftime("%Y-%m-%d"),
            "raw_sample_end": raw.index.max().strftime("%Y-%m-%d"),
            "raw_observations": int(len(raw)),
            "transformed_sample_start": estimation_transformed.index.min().strftime("%Y-%m-%d"),
            "transformed_sample_end": estimation_transformed.index.max().strftime("%Y-%m-%d"),
            "transformed_observations": int(len(estimation_transformed)),
        },
        "data_sources": metadata_df.to_dict(orient="records"),
        "stationarity_raw": raw_stationarity.to_dict(orient="records"),
        "stationarity_transformed": transformed_stationarity.to_dict(orient="records"),
        "stationarity_post_1984": post_1984_tests.to_dict(orient="records"),
        "descriptive_stats": desc_stats.to_dict(orient="records"),
        "smoothing_metrics": smoothing_metrics.to_dict(orient="records"),
        "var": var_results,
        "ordering_comparison": ordering_results.to_dict(orient="records"),
        "forecast_metrics": forecast_metrics.to_dict(orient="records"),
        "forecast_dm_tests": forecast_dm_tests.to_dict(orient="records"),
        "cointegration": cointegration_results,
        "figures": figure_paths,
        "warnings": {
            "smoothing": smoothing_figs.get("warnings", ""),
            "methodological": (
                "Use Delta r_t as preferred full-sample VAR if rate level remains non-stationary; "
                "treat level-rate VAR as sensitivity evidence."
            ),
        },
    }
    review_df = run_quality_review(results)
    results["quality_review"] = review_df.to_dict(orient="records")
    results["report_markdown"] = str(make_report_markdown(results))

    results_path = REPORT_DIR / "analysis_results.json"
    results_path.write_text(json.dumps(make_paths_portable(results), indent=2), encoding="utf-8")
    print(f"Saved results to {results_path}")
    print(f"Saved tables to {TABLE_DIR}")
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
