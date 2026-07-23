from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "tables"
FIG_DIR = PROJECT_ROOT / "figures"
RESULTS_JSON = PROJECT_ROOT / "reports" / "analysis_results.json"
OUTPUT_PDF = PROJECT_ROOT / "reports" / "analysis_report.pdf"


def read_results() -> dict:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return ""
    try:
        v = float(value)
        if abs(v) < 0.0001 and v != 0:
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    except Exception:
        return str(value)


def qdate(date_text: str) -> str:
    ts = pd.Timestamp(date_text)
    return str(ts.to_period("Q"))


def make_styles() -> dict:
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            alignment=TA_CENTER,
            spaceAfter=18,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#404040"),
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=12,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#2F5597"),
            spaceBefore=9,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.2,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            alignment=TA_LEFT,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
            spaceBefore=2,
            spaceAfter=8,
        ),
        "caption_top": ParagraphStyle(
            "caption_top",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#404040"),
            spaceBefore=6,
            spaceAfter=3,
        ),
        "cell": ParagraphStyle(
            "cell",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7,
            leading=8.5,
            alignment=TA_LEFT,
        ),
        "cell_center": ParagraphStyle(
            "cell_center",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7,
            leading=8.5,
            alignment=TA_CENTER,
        ),
        "cell_header": ParagraphStyle(
            "cell_header",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7,
            leading=8.5,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
    }
    return styles


def p(text: str, styles: dict, style: str = "body") -> Paragraph:
    return Paragraph(text, styles[style])


def cell(text, styles: dict, center: bool = False) -> Paragraph:
    return Paragraph(str(text), styles["cell_center" if center else "cell"])


def make_table(df: pd.DataFrame, styles: dict, col_widths=None, max_rows: int | None = None) -> Table:
    if max_rows is not None:
        df = df.head(max_rows)
    data = [[Paragraph(str(col), styles["cell_header"]) for col in df.columns]]
    for _, row in df.iterrows():
        data.append([cell(row[col], styles) for col in df.columns])
    table = Table(data, colWidths=col_widths, hAlign="CENTER", repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D9E2F3")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def add_titled_table(story: list, title: str, df: pd.DataFrame, styles: dict, col_widths=None, max_rows: int | None = None) -> None:
    story.append(KeepTogether([p(title, styles, "caption_top"), make_table(df, styles, col_widths=col_widths, max_rows=max_rows)]))
    story.append(Spacer(1, 0.14 * cm))


def add_image(
    story: list,
    path: str | Path,
    caption: str,
    styles: dict,
    width_cm: float = 16.4,
    max_height_cm: float = 15.5,
) -> None:
    path = Path(path)
    if not path.exists():
        story.append(p(f"[Missing figure: {path.name}]", styles, "small"))
        return
    story.append(p(caption, styles, "caption_top"))
    probe = Image(str(path))
    draw_width = width_cm * cm
    draw_height = probe.imageHeight * draw_width / probe.imageWidth
    max_height = max_height_cm * cm
    if draw_height > max_height:
        scale = max_height / draw_height
        draw_height *= scale
        draw_width *= scale
    # Pass both dimensions at construction time. Mutating Image.drawWidth/drawHeight after
    # construction can revert to the PNG's pixel dimensions in ReportLab.
    img = Image(str(path), width=draw_width, height=draw_height, kind="direct")
    img.hAlign = "CENTER"
    story.append(img)
    story.append(Spacer(1, 0.14 * cm))


def stationarity_compact(path: Path, variables: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    rows = []
    for variable in variables:
        sub = df[df["series"] == variable]
        adf = sub[(sub["test"] == "ADF") & (sub["specification"] == "constant")]
        kpss = sub[(sub["test"] == "KPSS") & (sub["specification"] == "constant")]
        rows.append(
            {
                "Variable": variable,
                "ADF p-value": fmt(adf.iloc[0]["p_value"], 4) if not adf.empty else "",
                "ADF decision": adf.iloc[0]["decision_5pct"] if not adf.empty else "",
                "KPSS p-value": fmt(kpss.iloc[0]["p_value"], 4) if not kpss.empty else "",
                "KPSS decision": kpss.iloc[0]["decision_5pct"] if not kpss.empty else "",
            }
        )
    return pd.DataFrame(rows)


def build_report() -> None:
    results = read_results()
    styles = make_styles()
    story: list = []
    meta = results["metadata"]

    # Title page
    story.append(Spacer(1, 2.5 * cm))
    story.append(p("Australian Macroeconomic VAR and Forecasting", styles, "title"))
    story.append(p("Australia: Inflation, Real GDP Growth, and Short-Term Interest Rates", styles, "subtitle"))
    story.append(Spacer(1, 0.6 * cm))
    title_rows = pd.DataFrame(
        [
            ["Author", meta["student"]],
            ["Country", meta["country"]],
            ["Raw sample", f"{qdate(meta['raw_sample_start'])} to {qdate(meta['raw_sample_end'])}"],
            [
                "Transformed VAR sample",
                f"{qdate(meta['transformed_sample_start'])} to {qdate(meta['transformed_sample_end'])}",
            ],
            ["Download date", meta["download_date"]],
        ],
        columns=["Item", "Value"],
    )
    story.append(make_table(title_rows, styles, col_widths=[5 * cm, 9 * cm]))
    story.append(Spacer(1, 0.8 * cm))
    story.append(
        p(
            "This report presents stationarity analysis, smoothing benchmarks, two VAR orderings, Granger causality, impulse responses, variance decomposition, expanding-window forecasting, cointegration testing, and a conditional VECM decision.",
            styles,
        )
    )
    story.append(PageBreak())

    # 1 Data
    story.append(p("1. Data and Transformations", styles, "h1"))
    story.append(
        p(
            "The assigned country is Australia. The empirical analysis uses quarterly FRED data for real GDP, the GDP deflator, and the short-term interest rate. The raw variables are collected first and all required transformations are computed manually.",
            styles,
        )
    )
    ds = pd.read_csv(TABLE_DIR / "data_sources.csv")
    ds_show = ds[["variable", "fred_id", "unit", "start", "end", "observations"]].copy()
    ds_show.columns = ["Variable", "FRED ID", "Unit", "Start", "End", "Obs."]
    add_titled_table(story, "Table 1. Data sources and raw sample coverage.", ds_show, styles, col_widths=[2.5 * cm, 3.2 * cm, 5.0 * cm, 2.2 * cm, 2.2 * cm, 1.3 * cm])
    story.append(
        p(
            "The transformed variables are annualized real GDP growth, annualized inflation from the GDP deflator, and the first difference of the short-term interest rate when stationarity requires it. The formulas are y_t = 400 Delta log(GDP_t), pi_t = 400 Delta log(P_t), and Delta r_t = r_t - r_{t-1}.",
            styles,
        )
    )
    add_image(story, FIG_DIR / "figure_01_raw_variables.png", "Figure 1. Raw Australian macroeconomic variables.", styles)
    add_image(story, FIG_DIR / "figure_02_transformed_variables.png", "Figure 2. Transformed variables used for stationary VAR analysis.", styles)

    # 2 Stationarity
    story.append(p("2. Stationarity Analysis", styles, "h1"))
    story.append(
        p(
            "The ADF test has a unit-root null, while the KPSS test has a stationarity null. Using both tests reduces the risk of basing transformations on a single test. Raw real GDP, the GDP deflator, and the interest-rate level all show non-stationary behavior in the long sample.",
            styles,
        )
    )
    raw_stat = stationarity_compact(
        TABLE_DIR / "stationarity_raw.csv",
        ["Real GDP level", "GDP deflator level", "3-month rate level"],
    )
    add_titled_table(story, "Table 2. Stationarity tests for raw variables, constant specification.", raw_stat, styles, col_widths=[4.2 * cm, 2.0 * cm, 4.1 * cm, 2.0 * cm, 4.1 * cm])
    trans_stat = stationarity_compact(
        TABLE_DIR / "stationarity_transformed.csv",
        ["Real GDP growth", "Inflation", "3-month rate level", "Change in 3-month rate"],
    )
    add_titled_table(story, "Table 3. Stationarity tests for transformed variables, constant specification.", trans_stat, styles, col_widths=[4.2 * cm, 2.0 * cm, 4.1 * cm, 2.0 * cm, 4.1 * cm])
    post_1984_stat = stationarity_compact(
        TABLE_DIR / "stationarity_post_1984.csv",
        ["Real GDP growth", "Inflation", "Change in 3-month rate"],
    )
    add_titled_table(story, "Table 4. Post-1984 stationarity robustness tests, constant specification.", post_1984_stat, styles, col_widths=[4.2 * cm, 2.0 * cm, 4.1 * cm, 2.0 * cm, 4.1 * cm])
    story.append(
        p(
            "The short-term rate level is not stationary in the full sample, while its first difference is stationary. Full-sample inflation has mixed evidence: ADF rejects a unit root at 5 percent, but KPSS rejects stationarity. Therefore the long-sample VAR is retained to satisfy the longest-sample requirement but interpreted cautiously. Table 4 shows that the post-1984 sample has cleaner ADF/KPSS support for the stationary transformed variables, so it is used as a robustness check for substantive policy interpretation. The preferred full-sample VAR uses Delta r_t; the level-rate r_t version remains sensitivity evidence only.",
            styles,
        )
    )
    desc = pd.read_csv(TABLE_DIR / "descriptive_stats.csv")
    desc_show = desc[["variable", "count", "mean", "std", "min", "median", "max"]].copy()
    for col in ["mean", "std", "min", "median", "max"]:
        desc_show[col] = desc_show[col].map(lambda x: fmt(x, 3))
    desc_show["count"] = desc_show["count"].astype(int)
    desc_show.columns = ["Variable", "Obs.", "Mean", "Std.", "Min", "Median", "Max"]
    add_titled_table(story, "Table 5. Descriptive statistics for transformed and sensitivity variables.", desc_show, styles, col_widths=[4.0 * cm, 1.5 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm])

    # 3 Smoothing
    story.append(p("3. Smoothing Analysis", styles, "h1"))
    story.append(
        p(
            "The smoothing task is conducted on the raw real GDP level. Real GDP has a strong trend and is seasonally adjusted, so SES, Holt, and Holt-Winters are compared with a naive last-value benchmark.",
            styles,
        )
    )
    smooth = pd.read_csv(TABLE_DIR / "smoothing_metrics.csv")
    smooth_best = smooth.sort_values("oos_rmse").iloc[0]
    smooth_second = smooth.sort_values("oos_rmse").iloc[1]
    smooth_show = smooth[["model", "in_sample_rmse", "in_sample_sse", "oos_rmse", "oos_mae", "oos_mape_pct", "n_forecasts"]].copy()
    for col in ["in_sample_rmse", "in_sample_sse", "oos_rmse", "oos_mae", "oos_mape_pct"]:
        smooth_show[col] = smooth_show[col].map(lambda x: fmt(x, 3))
    smooth_show.columns = ["Model", "In-sample RMSE", "In-sample SSE", "OOS RMSE", "OOS MAE", "OOS MAPE (%)", "N"]
    add_titled_table(story, "Table 6. In-sample fit and out-of-sample smoothing performance over the last 20 quarters.", smooth_show, styles, col_widths=[2.7 * cm, 2.0 * cm, 2.2 * cm, 1.8 * cm, 1.8 * cm, 1.9 * cm, 1.0 * cm])
    story.append(
        p(
            f"{smooth_best['model']} has the lowest out-of-sample RMSE ({smooth_best['oos_rmse']:.1f}), narrowly ahead of {smooth_second['model']} ({smooth_second['oos_rmse']:.1f}). The small difference should not be treated as decisive model superiority; it shows that the trend models dominate SES and the naive benchmark over this holdout.",
            styles,
        )
    )
    add_image(story, FIG_DIR / "figure_03_smoothing_forecasts.png", "Figure 3. Real GDP smoothing forecasts.", styles)

    # 4 VAR identification
    story.append(p("4. VAR Identification and Ordering", styles, "h1"))
    story.append(
        p(
            "The original course specification requests two orderings: [pi_t, y_t, r_t] and [y_t, pi_t, r_t]. Since the full-sample interest-rate level is non-stationary, the preferred stationary version replaces r_t with Delta r_t. The level-rate version is still reported as a sensitivity check.",
            styles,
        )
    )
    story.append(
        p(
            "Recursive Cholesky identification implies that earlier variables may contemporaneously affect later variables, while later variables affect earlier variables only with a lag. With the rate variable ordered last, the monetary-policy shock is interpreted as the unexpected part of the rate movement after current inflation and output-growth information is accounted for.",
            styles,
        )
    )
    story.append(
        p(
            "For a generic ordering [x1_t, x2_t, x3_t], the contemporaneous effect matrix is lower triangular: the first variable is contemporaneously exogenous to the other two, the second can contemporaneously affect the third, and the third does not contemporaneously affect the earlier variables.",
            styles,
        )
    )
    story.append(
        p(
            "Applied to [pi_t, y_t, Delta r_t], inflation is contemporaneously exogenous, output growth may respond within the quarter to inflation, and the rate may respond within the quarter to both. Applied to [y_t, pi_t, Delta r_t], output growth is contemporaneously exogenous and inflation may respond within the quarter to output growth. In both orderings the rate is last, so neither inflation nor output growth responds contemporaneously to the policy-rate innovation. This is why the ordering changes inflation/output shocks most, while the rate-shock responses are much less sensitive.",
            styles,
        )
    )

    # 5 VAR estimation
    story.append(p("5. VAR Estimation, Diagnostics, and Granger Causality", styles, "h1"))
    lag = pd.read_csv(TABLE_DIR / "var_lag_diagnostics_full_delta_rate.csv")
    lag_show = lag[["lag", "aic", "bic", "hqic", "stable", "whiteness_pvalue"]].copy()
    for col in ["aic", "bic", "hqic", "whiteness_pvalue"]:
        lag_show[col] = lag_show[col].map(lambda x: fmt(x, 4))
    lag_show.columns = ["Lag", "AIC", "BIC", "HQIC", "Stable", "Whiteness p"]
    add_titled_table(story, "Table 7. Lag diagnostics for the preferred full-sample Delta-rate VAR.", lag_show, styles, col_widths=[1.3 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 1.7 * cm, 2.5 * cm])
    story.append(
        p(
            "BIC favors a parsimonious lag length, but residual autocorrelation remains at short lags. AIC/FPE and the residual-whiteness test support a longer specification. The preferred full-sample stationary model is therefore VAR(6), which is stable and has a residual-whiteness p-value above 5 percent.",
            styles,
        )
    )
    main_var = results["var"]["specifications"]["full_delta_rate"]["orders"]["order_pi_y_r"]
    level_var = results["var"]["specifications"]["full_level_rate"]["orders"]["order_pi_y_r"]
    diag_df = pd.DataFrame(
        [
            {
                "Specification": "Preferred: Delta r_t, [pi, y, Delta r]",
                "Lag": main_var["lag"],
                "AIC": fmt(main_var["aic"], 3),
                "BIC": fmt(main_var["bic"], 3),
                "Stable": main_var["stable"],
                "Whiteness p": fmt(main_var["whiteness_pvalue"], 4),
            },
            {
                "Specification": "Sensitivity: r_t level, [pi, y, r]",
                "Lag": level_var["lag"],
                "AIC": fmt(level_var["aic"], 3),
                "BIC": fmt(level_var["bic"], 3),
                "Stable": level_var["stable"],
                "Whiteness p": fmt(level_var["whiteness_pvalue"], 4),
            },
        ]
    )
    add_titled_table(story, "Table 8. Primary Delta-rate VAR and r_t-level sensitivity diagnostics.", diag_df, styles, col_widths=[5.8 * cm, 1.2 * cm, 2.1 * cm, 2.1 * cm, 1.7 * cm, 2.2 * cm])
    story.append(
        p(
            "The exact r_t-level sensitivity model is stable, but its selected VAR(5) has a borderline residual-whiteness p-value of 0.049, just below the 5 percent benchmark. It is therefore retained transparently as a specification-aligned sensitivity model, with its two-ordering Granger and FEVD tables under tables/ and its IRF grids under figures/, while the diagnostics-cleaner Delta-rate model remains the basis for the main inference.",
            styles,
        )
    )
    gc = pd.read_csv(TABLE_DIR / "var_granger_full_delta_rate_order_pi_y_r.csv")
    gc_show = gc[gc["causing"] == "all other variables"][["caused", "causing", "test_statistic", "p_value", "decision_5pct"]].copy()
    gc_show["test_statistic"] = gc_show["test_statistic"].map(lambda x: fmt(x, 3))
    gc_show["p_value"] = gc_show["p_value"].map(lambda x: fmt(x, 4))
    gc_show.columns = ["Dependent variable", "Causing block", "Wald statistic", "p-value", "Decision"]
    add_titled_table(story, "Table 9. Block Granger causality tests for the preferred ordering.", gc_show, styles, col_widths=[3.6 * cm, 4.0 * cm, 2.5 * cm, 2.0 * cm, 4.0 * cm])
    story.append(
        p(
            "These tests should be read as predictive causality tests, not as proof of structural economic causality. The ordering is less central for Granger causality because the tests use lagged variables; it matters much more for orthogonalized IRFs and FEVD.",
            styles,
        )
    )

    # 6 IRF FEVD
    story.append(p("6. Impulse Responses and Variance Decomposition", styles, "h1"))
    story.append(
        p(
            "Impulse responses are computed with orthogonalized one-standard-deviation shocks. The main economic object is the response of inflation and real GDP growth to a monetary-policy-rate movement. Confidence intervals and ordering sensitivity should be considered before drawing policy conclusions.",
            styles,
        )
    )
    add_image(
        story,
        FIG_DIR / "irf_grid_full_delta_rate_order_pi_y_r.png",
        "Figure 4. Orthogonalized IRFs with 95% asymptotic confidence bands, ordering [pi_t, y_t, Delta r_t].",
        styles,
        max_height_cm=17.0,
    )
    add_image(
        story,
        FIG_DIR / "irf_grid_full_delta_rate_order_y_pi_r.png",
        "Figure 5. Orthogonalized IRFs with 95% asymptotic confidence bands, ordering [y_t, pi_t, Delta r_t].",
        styles,
        max_height_cm=17.0,
    )
    story.append(
        p(
            "For a positive Delta r_t shock, inflation initially rises rather than falls, which is a short-run price puzzle and may reflect policy reacting to information not fully captured by the three-variable system. Real GDP growth turns negative around quarters 2-6, but the confidence bands are wide for much of the horizon. The rate-shock responses are very similar across the two orderings because the rate remains last in both; the larger ordering differences appear in responses to inflation and output shocks in the full IRF grids.",
            styles,
        )
    )
    fevd = pd.read_csv(TABLE_DIR / "var_fevd_full_delta_rate_order_pi_y_r.csv")
    fevd_show = fevd[fevd["response"].isin(["y_growth", "inflation"])].copy()
    value_cols = [c for c in fevd_show.columns if c.startswith("share_due_to_")]
    for col in value_cols:
        fevd_show[col] = fevd_show[col].map(lambda x: fmt(100 * float(x), 1))
    fevd_show = fevd_show[["response", "horizon"] + value_cols]
    fevd_show.columns = ["Response", "Horizon"] + [c.replace("share_due_to_", "% due to ") for c in value_cols]
    add_titled_table(story, "Table 10. FEVD for inflation and output growth, preferred ordering; shares in percent.", fevd_show, styles, col_widths=[2.8 * cm, 1.4 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm])
    ordering = pd.read_csv(TABLE_DIR / "var_ordering_comparison_full_delta_rate.csv")
    gc_order = ordering[ordering["statistic"] == "Pairwise Granger p-value"].copy()
    for col in ["order_pi_y_drate", "order_y_pi_drate"]:
        gc_order[col] = gc_order[col].map(lambda x: fmt(x, 4))
    gc_order = gc_order[["relationship", "order_pi_y_drate", "order_y_pi_drate", "interpretation"]]
    gc_order.columns = ["Relationship", "p: [pi, y, Delta r]", "p: [y, pi, Delta r]", "Interpretation"]
    add_titled_table(story, "Table 11. Pairwise Granger-causality comparison across the two orderings.", gc_order, styles, col_widths=[3.5 * cm, 2.4 * cm, 2.4 * cm, 7.0 * cm])
    fevd_order = ordering[(ordering["statistic"] == "FEVD share at 8 quarters")].copy()
    for col in ["order_pi_y_drate", "order_y_pi_drate"]:
        fevd_order[col] = fevd_order[col].map(lambda x: fmt(100 * float(x), 1))
    fevd_order = fevd_order[["relationship", "order_pi_y_drate", "order_y_pi_drate", "interpretation"]]
    fevd_order.columns = ["Relationship", "%: [pi, y, Delta r]", "%: [y, pi, Delta r]", "Interpretation"]
    add_titled_table(story, "Table 12. FEVD ordering comparison at the 8-quarter horizon.", fevd_order, styles, col_widths=[3.5 * cm, 2.4 * cm, 2.4 * cm, 7.0 * cm])
    story.append(
        p(
            "Table 11 confirms that pairwise Granger-causality p-values are invariant to a pure permutation of the reduced-form VAR. Table 12 and Figures 4-5 show that orthogonalized variance attribution and responses to inflation/output shocks can differ with the recursive ordering. This distinction is the substantive implication of the Cholesky restriction.",
            styles,
        )
    )

    # 7 Forecasting
    # Keep the compact forecast table with its interpretation instead of stranding its header at a page boundary.
    story.append(PageBreak())
    story.append(p("7. Expanding-Window Forecasting", styles, "h1"))
    story.append(
        p(
            "The selected [pi_t, y_t, Delta r_t] VAR is compared with AR(4), naive last-value, and historical-mean benchmarks using expanding-window one-step-ahead forecasts. The VAR lag is selected using only the initial training sample, so holdout observations do not influence model selection. RMSE, MAE, and MASE are reported because GDP growth can be close to zero or negative, making MAPE unstable.",
            styles,
        )
    )
    fc_metrics = pd.read_csv(TABLE_DIR / "forecast_model_metrics.csv")
    for window_name, table_title in [
        ("Full holdout (2020Q2-2025Q1)", "Table 13a. Full 20-quarter forecast holdout."),
        ("Stability window (2022Q1-2025Q1)", "Table 13b. Post-disruption stability window."),
    ]:
        fc_show = fc_metrics.loc[fc_metrics["evaluation_window"].eq(window_name), ["model", "rmse", "mae", "mase", "mean_error", "n_forecasts"]].copy()
        for col in ["rmse", "mae", "mase", "mean_error"]:
            fc_show[col] = fc_show[col].map(lambda x: fmt(x, 3))
        fc_show.columns = ["Model", "RMSE", "MAE", "MASE", "Mean error", "N"]
        add_titled_table(story, table_title, fc_show, styles, col_widths=[3.8 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.5 * cm, 1.2 * cm])
    dm_tests = pd.read_csv(TABLE_DIR / "forecast_dm_tests.csv")
    dm_show = dm_tests[
        dm_tests["evaluation_window"].eq("Full holdout (2020Q2-2025Q1)")
        & dm_tests["loss"].eq("squared_error")
        & dm_tests["model_a"].eq("VAR")
    ][["model_b", "dm_statistic", "p_value", "p_value_holm", "lower_point_loss"]].copy()
    for col in ["dm_statistic", "p_value", "p_value_holm"]:
        dm_show[col] = dm_show[col].map(lambda x: fmt(x, 3))
    dm_show.columns = ["Comparator", "DM statistic", "Raw p", "Holm p", "Lower point loss"]
    add_titled_table(
        story,
        "Table 13c. VAR pairwise Diebold-Mariano tests, full holdout and squared-error loss.",
        dm_show,
        styles,
        col_widths=[3.8 * cm, 2.5 * cm, 2.0 * cm, 2.0 * cm, 3.5 * cm],
    )
    dm_significant = int((dm_tests["p_value_holm"] < 0.05).sum())
    story.append(
        p(
            f"The full holdout starts in 2020Q2 and is dominated by the COVID-19 contraction and rebound. AR(4) has a slightly lower full-window RMSE than VAR, while VAR has lower MAE. VAR modestly improves on AR(4) in the 2022Q1-2025Q1 stability window, but the historical-mean benchmark has the lowest RMSE in both windows. Across all 24 pairwise comparisons covering both windows and both loss functions, {dm_significant} remain significant at 5% after Holm correction. The tests therefore do not establish a forecasting advantage for the multivariate model. With only 20 and 13 forecasts, however, non-rejection should not be interpreted as proof of equal predictive accuracy.",
            styles,
        )
    )
    add_image(story, FIG_DIR / "figure_06_forecast_comparison.png", "Figure 6. Expanding-window GDP-growth forecasts and naive benchmark.", styles)

    # 8 Cointegration and VECM
    story.append(PageBreak())
    story.append(p("8. Cointegration and Conditional VECM Decision", styles, "h1"))
    story.append(
        p(
            "For comparability with the original course specification, the primary cointegration analysis uses the raw GDP-deflator index and raw real-GDP level. Visual co-movement is not sufficient for cointegration; the residual from a long-run relation must be stationary. Log-level tests are retained in the supplementary tables as a robustness check, not as the primary specification.",
            styles,
        )
    )
    add_image(story, FIG_DIR / "figure_07_raw_levels_cointegration.png", "Figure 7. Raw real GDP and GDP-deflator levels for cointegration analysis.", styles)
    eg = pd.read_csv(TABLE_DIR / "cointegration_engle_granger.csv")
    eg = eg[eg["scale"] == "Raw levels (assignment specification)"].copy()
    eg_show = eg[["dependent", "regressor", "trend", "statistic", "p_value", "decision_5pct"]].copy()
    eg_show["statistic"] = eg_show["statistic"].map(lambda x: fmt(x, 3))
    eg_show["p_value"] = eg_show["p_value"].map(lambda x: fmt(x, 4))
    eg_show.columns = ["Dependent", "Regressor", "Trend", "Statistic", "p-value", "Decision"]
    add_titled_table(story, "Table 14. Engle-Granger tests using raw price-index and real-GDP levels.", eg_show, styles, col_widths=[3.1 * cm, 3.1 * cm, 2.8 * cm, 2.0 * cm, 2.0 * cm, 3.5 * cm])
    joh = pd.read_csv(TABLE_DIR / "cointegration_johansen.csv")
    selected_kdiff = results["cointegration"]["selected_k_ar_diff_bic"]
    joh_sel = joh[
        (joh["scale"] == "Raw levels (assignment specification)")
        & (joh["deterministic"].isin(["constant", "linear trend"]))
        & (joh["k_ar_diff"] == selected_kdiff)
        & (joh["h0"] == "rank = 0")
    ].copy()
    joh_sel = joh_sel[["deterministic", "k_ar_diff", "trace_stat", "trace_5pct_cv", "trace_decision_5pct"]]
    for col in ["trace_stat", "trace_5pct_cv"]:
        joh_sel[col] = joh_sel[col].map(lambda x: fmt(x, 3))
    joh_sel.columns = ["Deterministic terms", "Lag differences", "Trace stat.", "5% CV", "Decision"]
    add_titled_table(story, "Table 15. BIC-selected Johansen rank tests using raw price-index and real-GDP levels.", joh_sel, styles, col_widths=[3.8 * cm, 2.2 * cm, 2.4 * cm, 2.0 * cm, 4.0 * cm])
    story.append(
        p(
            f"For the primary raw-level specification, Engle-Granger does not reject no cointegration under either deterministic specification, and the BIC-selected Johansen lag-difference specification (k_diff = {selected_kdiff}) does not reject rank zero with either a constant or linear trend. There is therefore no robust raw-level evidence for a stable error-correction relation, so a VECM is not estimated. Possible reasons include structural changes in inflation and monetary-policy regimes, a long-run relation that is not constant over the full sample, and the limitations of a bivariate relation that omits productivity, population, and external-sector factors. Estimating a VECM despite this evidence would risk treating a non-equilibrium residual as an error-correction term.",
            styles,
        )
    )
    add_image(
        story,
        FIG_DIR / "cointegration_residual_raw_gdp_deflator_on_real_gdp.png",
        "Figure 8. Residuals from GDP-deflator level on real-GDP level.",
        styles,
    )

    # 9 Robustness and conclusion
    story.append(p("9. Robustness and Conclusion", styles, "h1"))
    story.append(
        p(
            "Two robustness ideas are built into the empirical workflow. First, the level-rate VAR is reported as a sensitivity check because the original notation uses r_t, even though Delta r_t is preferred for full-sample stationarity. Second, the post-1984 sample checks whether the transformed-variable results are sensitive to long-sample regime variation. Its stationarity tests, VAR diagnostics, and IRF are reported directly above; post-1993 estimates remain reproducible supplementary output rather than a separate substantive conclusion.",
            styles,
        )
    )
    story.append(
        p(
            "Overall, the project finds that careful transformation and diagnostic testing matter. The preferred stationary VAR uses real GDP growth, inflation, and the change in the short-term rate. The monetary-policy ordering is economically justified by the assumption that interest-rate decisions can respond contemporaneously to macroeconomic conditions, while their effects on inflation and output occur with a lag. The primary raw-level cointegration evidence does not support a stable long-run relation between the price index and real GDP, so VECM is deliberately not estimated.",
            styles,
        )
    )

    post_1984_var = results["var"]["specifications"]["post_1984_delta_rate"]["orders"]["order_pi_y_r"]
    post_1984_summary = pd.DataFrame(
        [
            {
                "Sample": "1968Q2-2025Q1 full sample",
                "Lag": main_var["lag"],
                "Stable": main_var["stable"],
                "Whiteness p": fmt(main_var["whiteness_pvalue"], 4),
            },
            {
                "Sample": "1984Q1-2025Q1 robustness",
                "Lag": post_1984_var["lag"],
                "Stable": post_1984_var["stable"],
                "Whiteness p": fmt(post_1984_var["whiteness_pvalue"], 4),
            },
        ]
    )
    add_titled_table(story, "Table 16. Full-sample and post-1984 Delta-rate VAR diagnostic comparison.", post_1984_summary, styles, col_widths=[6.0 * cm, 2.0 * cm, 2.5 * cm, 3.0 * cm])
    add_image(
        story,
        FIG_DIR / "irf_grid_post_1984_delta_rate_order_pi_y_r.png",
        "Figure 9. Post-1984 orthogonalized IRFs with 95% asymptotic confidence bands, ordering [pi_t, y_t, Delta r_t].",
        styles,
        max_height_cm=17.0,
    )

    story.append(PageBreak())
    story.append(p("References", styles, "h1"))
    refs = [
        "Stock, J. H., and Watson, M. W. (2001). Vector Autoregressions. Journal of Economic Perspectives, 15(4), 101-115.",
        "Lettau, M., Ludvigson, S., and Steindel, C. (2002). Monetary Policy Transmission through the Consumption-Wealth Channel. Federal Reserve Bank of New York Economic Policy Review.",
        "Course lecture materials: Time Series Analysis, Dr Olga Klinkowska.",
        "FRED, Federal Reserve Bank of St. Louis, Australian macroeconomic series listed in Table 1.",
    ]
    for ref in refs:
        story.append(p(ref, styles, "body"))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Page {doc.page}")
        canvas.drawString(1.6 * cm, 1.0 * cm, "Australian Macro VAR")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        rightMargin=1.55 * cm,
        leftMargin=1.55 * cm,
        topMargin=1.45 * cm,
        bottomMargin=1.45 * cm,
        title="Australian Macroeconomic VAR and Forecasting",
        author="Youngjun Son",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build_report()
    print(f"Saved report to {OUTPUT_PDF}")
