"""Plotly chart builders shared by every page. Every function takes a
src.palette.Palette so charts match whichever Light/Dark mode is active
(see src/theme.py). All charts use the validated palette: one hue per
class (identity), a single blue ramp for magnitude, and never a
dual-axis combo chart."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.palette import Palette


def _layout(pal: Palette) -> dict:
    return dict(
        plot_bgcolor=pal.surface,
        paper_bgcolor=pal.surface,
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color=pal.text_primary),
        margin=dict(l=40, r=20, t=50, b=40),
    )


def class_balance_chart(labels: pd.Series, class_labels: list[str], pal: Palette) -> go.Figure:
    counts = labels.value_counts().reindex(class_labels).fillna(0)
    colors = [pal.class_color_map(class_labels)[c] for c in class_labels]
    fig = go.Figure(
        go.Bar(
            x=class_labels,
            y=counts.values,
            marker_color=colors,
            hovertemplate="%{x}<br>%{y} rows<extra></extra>",
        )
    )
    fig.update_layout(
        title="Class balance",
        yaxis_title="Rows",
        xaxis_tickangle=-30,
        showlegend=False,
        **_layout(pal),
    )
    fig.update_yaxes(gridcolor=pal.gridline, zerolinecolor=pal.baseline)
    return fig


def confusion_matrix_heatmap(cm_df: pd.DataFrame, pal: Palette) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=cm_df.values,
            x=list(cm_df.columns),
            y=list(cm_df.index),
            colorscale=[[i / (len(pal.sequential_blue) - 1), c] for i, c in enumerate(pal.sequential_blue)],
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
            colorbar=dict(title="Count"),
        )
    )
    fig.update_layout(
        title="Confusion matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis_autorange="reversed",
        **_layout(pal),
    )
    return fig


def feature_importance_chart(importances: np.ndarray, feature_names: list[str], pal: Palette, top_n: int = 15) -> go.Figure:
    order = np.argsort(importances)[::-1][:top_n]
    names = [feature_names[i] for i in order][::-1]
    values = importances[order][::-1]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=pal.series_a,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Feature importance",
        xaxis_title="Importance",
        showlegend=False,
        **_layout(pal),
    )
    fig.update_xaxes(gridcolor=pal.gridline, zerolinecolor=pal.baseline)
    return fig


def roc_curve_chart(curves: dict, class_labels: list[str], pal: Palette) -> go.Figure:
    colors = pal.class_color_map(class_labels)
    fig = go.Figure()
    for idx, (fpr, tpr, roc_auc) in curves.items():
        label = class_labels[idx]
        fig.add_trace(
            go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"{label} (AUC {roc_auc:.2f})",
                line=dict(color=colors[label], width=2),
                hovertemplate="FPR %{x:.2f}, TPR %{y:.2f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Chance",
            line=dict(color=pal.baseline, width=1, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title="ROC curves (one-vs-rest) — click legend entries to isolate a class",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        legend=dict(font=dict(size=10)),
        **_layout(pal),
    )
    return fig


def training_curve_chart(train_values: list[float], val_values: list[float], metric_name: str, pal: Palette) -> go.Figure:
    epochs = list(range(1, len(train_values) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=train_values, mode="lines", name="Train",
        line=dict(color=pal.series_a, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=val_values, mode="lines", name="Validation",
        line=dict(color=pal.series_b, width=2),
    ))
    fig.update_layout(
        title=f"{metric_name} over training",
        xaxis_title="Epoch",
        yaxis_title=metric_name,
        **_layout(pal),
    )
    fig.update_yaxes(gridcolor=pal.gridline, zerolinecolor=pal.baseline)
    return fig


def model_comparison_chart(metrics_by_model: dict[str, dict[str, float]], pal: Palette) -> go.Figure:
    """Grouped bar chart: one group per metric, one bar per model."""
    metric_names = list(next(iter(metrics_by_model.values())).keys())
    fig = go.Figure()
    series_colors = [pal.series_a, pal.series_b]
    for color, (model_name, metrics) in zip(series_colors, metrics_by_model.items()):
        fig.add_trace(go.Bar(
            x=metric_names,
            y=[metrics[m] for m in metric_names],
            name=model_name,
            marker_color=color,
            hovertemplate="%{x}: %{y:.3f}<extra></extra>",
        ))
    fig.update_layout(
        title="Model comparison",
        yaxis_title="Score",
        barmode="group",
        **_layout(pal),
    )
    fig.update_yaxes(gridcolor=pal.gridline, zerolinecolor=pal.baseline, range=[0, 1])
    return fig
