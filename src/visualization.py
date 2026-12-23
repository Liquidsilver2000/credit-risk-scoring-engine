"""Accessible Plotly views shared by the app and notebook."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

NAVY = "#080C16"
CYAN = "#42DCE8"
ORANGE = "#FFAD66"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"


def style_figure(figure: go.Figure, height: int = 390) -> go.Figure:
    """Apply a restrained dark theme with readable labels and shape encoding."""
    figure.update_layout(
        height=height,
        margin={"l": 52, "r": 24, "t": 48, "b": 52},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
        colorway=[CYAN, ORANGE, "#B7A6FF"],
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def calibration_figure(table: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"color": MUTED, "dash": "dot"},
            hoverinfo="skip",
        )
    )
    styles = {
        "Logistic scorecard": (CYAN, "solid", "circle"),
        "Gradient boosting": (ORANGE, "dash", "diamond"),
    }
    for model_name, group in table.groupby("model", sort=False):
        color, dash, symbol = styles.get(model_name, ("#B7A6FF", "dashdot", "square"))
        figure.add_trace(
            go.Scatter(
                x=group["mean_predicted"],
                y=group["observed_rate"],
                mode="lines+markers",
                name=model_name,
                line={"color": color, "dash": dash, "width": 2.5},
                marker={"color": color, "symbol": symbol, "size": 8},
                customdata=group[["count"]],
                hovertemplate=(
                    "Mean predicted %{x:.1%}<br>Observed %{y:.1%}"
                    "<br>Applications %{customdata[0]:,}<extra>" + model_name + "</extra>"
                ),
            )
        )
    figure.update_xaxes(title="Mean predicted 12-month default risk", tickformat=".0%")
    figure.update_yaxes(title="Observed default rate", tickformat=".0%")
    return style_figure(figure)


def cutoff_figure(curve: pd.DataFrame, selected_cutoff: float) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=curve["cutoff"],
            y=curve["approval_rate"],
            mode="lines+markers",
            name="Approval rate",
            line={"color": CYAN, "width": 3},
            marker={"symbol": "circle", "size": 6},
            hovertemplate="Cutoff %{x:.0%}<br>Approved %{y:.1%}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=curve["cutoff"],
            y=curve["missed_default_rate"],
            mode="lines+markers",
            name="Missed-default share",
            line={"color": ORANGE, "width": 2.5, "dash": "dash"},
            marker={"symbol": "diamond", "size": 7},
            hovertemplate="Cutoff %{x:.0%}<br>Missed defaults %{y:.1%}<extra></extra>",
        )
    )
    figure.add_vline(
        x=selected_cutoff,
        line_color=TEXT,
        line_dash="dot",
        annotation_text=f"Selected {selected_cutoff:.0%}",
        annotation_font_color=TEXT,
    )
    figure.update_xaxes(title="Maximum predicted risk", tickformat=".0%")
    figure.update_yaxes(title="Share of applications or all defaults", tickformat=".0%", range=[0, 1.02])
    return style_figure(figure)


def applicant_explorer_figure(
    sample: pd.DataFrame, selected: pd.Series, probability_column: str, cutoff: float
) -> go.Figure:
    """Link a selected household across the map, details, and contributions."""
    figure = go.Figure()
    for approved, label, symbol in ((True, "Accepted · circle", "circle"), (False, "Rejected · cross", "x")):
        group = sample.loc[(sample[probability_column] <= cutoff) == approved]
        figure.add_trace(
            go.Scatter(
                x=group["credit_utilization"] * 100,
                y=group["debt_to_income"] * 100,
                mode="markers",
                name=label,
                marker={
                    "size": 8,
                    "symbol": symbol,
                    "opacity": 0.72,
                    "color": group[probability_column],
                    "cmin": 0,
                    "cmax": 0.5,
                    "colorscale": [[0, CYAN], [0.5, "#F4D35E"], [1, ORANGE]],
                    "showscale": approved,
                    "colorbar": {"title": "Predicted risk", "tickformat": ".0%"} if approved else None,
                },
                customdata=group[["application_id", probability_column, "outcome_12m"]],
                hovertemplate=(
                    "%{customdata[0]}<br>Utilization %{x:.1f}%<br>Debt/income %{y:.1f}%"
                    "<br>Predicted risk %{customdata[1]:.1%}"
                    "<br>Observed default %{customdata[2]}<extra></extra>"
                ),
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[selected["credit_utilization"] * 100],
            y=[selected["debt_to_income"] * 100],
            mode="markers",
            name="Selected applicant · diamond",
            marker={
                "size": 18,
                "symbol": "diamond",
                "color": "rgba(0,0,0,0)",
                "line": {"color": TEXT, "width": 2.5},
            },
            customdata=[[selected["application_id"], selected[probability_column], selected["outcome_12m"]]],
            hovertemplate="Selected %{customdata[0]}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Credit utilization (%)")
    figure.update_yaxes(title="Debt-to-income ratio (%)")
    return style_figure(figure, height=440)


def contribution_figure(contributions: pd.DataFrame) -> go.Figure:
    ordered = contributions.sort_values("contribution")
    colors = [ORANGE if value > 0 else CYAN for value in ordered["contribution"]]
    figure = go.Figure(
        go.Bar(
            x=ordered["contribution"],
            y=ordered["feature"],
            orientation="h",
            marker={"color": colors},
            text=[f"{value:+.3f}" for value in ordered["contribution"]],
            textposition="outside",
            customdata=ordered[["woe", "coefficient"]],
            hovertemplate=(
                "%{y}<br>WOE %{customdata[0]:.3f}<br>Coefficient %{customdata[1]:.3f}"
                "<br>Log-odds contribution %{x:+.3f}<extra></extra>"
            ),
        )
    )
    figure.add_vline(x=0, line_color=MUTED, line_width=1)
    figure.update_xaxes(title="Contribution to default log-odds (+ raises risk)")
    figure.update_yaxes(title="")
    return style_figure(figure, height=390)


def utilization_distribution_figure(applications: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for split, color in (("train", CYAN), ("validation", "#B7A6FF"), ("test", ORANGE)):
        group = applications.loc[applications["split"] == split]
        figure.add_trace(
            go.Histogram(
                x=group["credit_utilization"],
                name=split.title(),
                opacity=0.58,
                nbinsx=30,
                marker={"color": color},
                hovertemplate="Utilization %{x:.1%}<br>Applications %{y:,}<extra></extra>",
            )
        )
    figure.update_layout(barmode="overlay")
    figure.update_xaxes(title="Credit utilization", tickformat=".0%")
    figure.update_yaxes(title="Applications")
    return style_figure(figure, height=350)
