from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from australia_macro_var import (  # noqa: E402
    FRED_SERIES,
    diebold_mariano_test,
    forecast_metrics,
    holm_adjust_pvalues,
    transform_data,
)


def test_transformations_use_annualized_log_changes_and_rate_difference() -> None:
    index = pd.date_range("2020-01-01", periods=5, freq="QS")
    raw = pd.DataFrame(
        {
            "real_gdp": [100.0, 101.0, 102.0, 104.0, 105.0],
            "gdp_deflator": [100.0, 100.5, 101.0, 101.8, 102.4],
            "rate_3m": [1.0, 1.1, 1.0, 1.4, 1.3],
        },
        index=index,
    )

    transformed = transform_data(raw)

    assert transformed.loc[index[1], "y_growth"] == pytest.approx(400 * np.log(101 / 100))
    assert transformed.loc[index[1], "inflation"] == pytest.approx(400 * np.log(100.5 / 100))
    assert transformed.loc[index[1], "d_rate_3m"] == pytest.approx(0.1)


def test_forecast_metrics_match_manual_errors() -> None:
    actual = pd.Series([1.0, 2.0, 4.0])
    predicted = pd.Series([1.0, 3.0, 2.0])

    metrics = forecast_metrics(actual, predicted, include_mape=False)

    assert metrics["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["mean_error"] == pytest.approx(1 / 3)
    assert metrics["n_forecasts"] == 3


def test_diebold_mariano_test_detects_lower_loss_and_is_symmetric() -> None:
    actual = pd.Series(np.zeros(12))
    forecast_a = pd.Series([0.2, 0.4, 0.5, 0.7, 0.9, 1.0, 1.2, 1.3, 1.5, 1.7, 1.8, 2.0])
    forecast_b = pd.Series([0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.4, 0.5, 0.5, 0.6, 0.6])

    result = diebold_mariano_test(actual, forecast_a, forecast_b, loss="squared_error")
    reversed_result = diebold_mariano_test(
        actual, forecast_b, forecast_a, loss="squared_error"
    )

    assert result["mean_loss_differential"] > 0
    assert result["dm_statistic"] > 0
    assert result["p_value"] < 0.05
    assert reversed_result["dm_statistic"] == pytest.approx(-result["dm_statistic"])
    assert reversed_result["p_value"] == pytest.approx(result["p_value"])
    assert result["n_forecasts"] == 12


def test_holm_adjustment_is_monotone_and_never_reduces_pvalues() -> None:
    raw = np.array([0.01, 0.04, 0.03, 0.20])

    adjusted = holm_adjust_pvalues(raw)

    assert np.all(adjusted >= raw)
    assert np.all((0 <= adjusted) & (adjusted <= 1))
    assert adjusted[np.argmin(raw)] == pytest.approx(0.04)


def test_source_catalog_uses_expected_australian_series() -> None:
    assert {item["fred_id"] for item in FRED_SERIES.values()} == {
        "NGDPRSAXDCAUQ",
        "NGDPDSAIXAUQ",
        "IR3TIB01AUQ156N",
    }


def test_committed_forecast_outputs_include_strict_benchmarks() -> None:
    metrics = pd.read_csv(PROJECT_ROOT / "tables" / "forecast_model_metrics.csv")
    expected_models = {"VAR", "AR(4)", "Naive last value", "Historical mean"}
    expected_windows = {
        "Full holdout (2020Q2-2025Q1)",
        "Stability window (2022Q1-2025Q1)",
    }

    assert set(metrics["model"]) == expected_models
    assert set(metrics["evaluation_window"]) == expected_windows
    assert {"rmse", "mae", "mase", "mean_error", "n_forecasts"}.issubset(metrics.columns)
    assert metrics.groupby("evaluation_window")["model"].nunique().eq(4).all()

    dm_tests = pd.read_csv(PROJECT_ROOT / "tables" / "forecast_dm_tests.csv")
    assert len(dm_tests) == 24
    assert set(dm_tests["loss"]) == {"squared_error", "absolute_error"}
    assert set(dm_tests["evaluation_window"]) == expected_windows
    assert dm_tests["p_value"].between(0, 1).all()
    assert dm_tests["p_value_holm"].between(0, 1).all()
    assert (dm_tests["p_value_holm"] >= dm_tests["p_value"]).all()


def test_results_document_stationarity_and_cointegration_caveats() -> None:
    results_text = (PROJECT_ROOT / "reports" / "analysis_results.json").read_text(encoding="utf-8")
    results = json.loads(results_text)
    review = {row["item"]: row["status"] for row in results["quality_review"]}

    assert review["Interest-rate transformation"] == "PASS"
    assert review["Preferred VAR stability"] == "PASS"
    assert review["VECM condition"] == "PASS"
    assert results["cointegration"]["robust_cointegration"] is False
    assert "C:\\\\Users\\" not in results_text
