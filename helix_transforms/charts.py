"""Chart specs and Plotly-compatible figure dictionary construction."""

from __future__ import annotations

import json
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd


class ChartSpecError(ValueError):
    """Raised when a chart spec is malformed or incompatible with a dataframe."""


CHART_TYPES = {
    "bar",
    "line",
    "scatter",
    "area",
    "pie",
    "histogram",
    "box",
    "heatmap",
    "table",
    "metric",
}
METRIC_AGG_FUNCS = {"sum", "mean", "median", "min", "max", "count", "nunique", "first", "last"}


@dataclass(frozen=True)
class ChartSpec:
    """A JSON-serializable chart specification."""

    spec: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "spec", validate_chart_spec(self.spec))

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-compatible dictionary."""

        return dict(self.spec)

    def to_json(self, **kwargs: Any) -> str:
        """Serialize the chart spec to JSON."""

        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_json(cls, value: str) -> "ChartSpec":
        """Parse and validate a chart spec from JSON text."""

        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ChartSpecError(f"invalid ChartSpec JSON: {exc}") from exc
        return cls(payload)


def validate_chart_spec(spec: ChartSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a chart spec."""

    if isinstance(spec, ChartSpec):
        return spec.to_dict()
    if not isinstance(spec, Mapping):
        raise ChartSpecError("ChartSpec must be an object")

    chart_type = spec.get("type")
    if not isinstance(chart_type, str) or chart_type not in CHART_TYPES:
        raise ChartSpecError(f"chart type must be one of {sorted(CHART_TYPES)}")

    normalized = dict(spec)
    for field in ("x", "y", "z", "color", "title", "names", "values"):
        if field in normalized and normalized[field] is not None and not isinstance(normalized[field], str):
            raise ChartSpecError(f"chart field {field!r} must be a string or null")

    if "columns" in normalized:
        columns = normalized["columns"]
        if not isinstance(columns, list) or not all(isinstance(item, str) and item for item in columns):
            raise ChartSpecError("chart field 'columns' must be a list of non-empty strings")

    if "nbins" in normalized:
        nbins = normalized["nbins"]
        if not isinstance(nbins, int) or isinstance(nbins, bool) or nbins <= 0:
            raise ChartSpecError("chart field 'nbins' must be a positive integer")

    if "max_rows" in normalized:
        max_rows = normalized["max_rows"]
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows <= 0:
            raise ChartSpecError("chart field 'max_rows' must be a positive integer")

    if "aggregate" in normalized:
        aggregate = normalized["aggregate"]
        if not isinstance(aggregate, str) or aggregate not in METRIC_AGG_FUNCS:
            raise ChartSpecError(f"chart aggregate must be one of {sorted(METRIC_AGG_FUNCS)}")

    try:
        json.dumps(normalized, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ChartSpecError(f"ChartSpec must be JSON serializable: {exc}") from exc
    return normalized


def to_plotly(df: pd.DataFrame, chart_spec: ChartSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Build a Plotly-compatible figure dictionary from ``df`` and ``chart_spec``."""

    spec = validate_chart_spec(chart_spec)
    chart_type = spec["type"]

    if chart_type == "bar":
        data = _xy_traces(df, spec, trace_type="bar")
    elif chart_type == "line":
        data = _xy_traces(df, spec, trace_type="scatter", mode="lines")
    elif chart_type == "scatter":
        data = _xy_traces(df, spec, trace_type="scatter", mode="markers")
    elif chart_type == "area":
        data = _xy_traces(df, spec, trace_type="scatter", mode="lines", fill="tozeroy")
    elif chart_type == "pie":
        data = [_pie_trace(df, spec)]
    elif chart_type == "histogram":
        data = _histogram_traces(df, spec)
    elif chart_type == "box":
        data = _box_traces(df, spec)
    elif chart_type == "heatmap":
        data = [_heatmap_trace(df, spec)]
    elif chart_type == "table":
        data = [_table_trace(df, spec)]
    elif chart_type == "metric":
        data = [_metric_trace(df, spec)]
    else:  # pragma: no cover - validate_chart_spec prevents this
        raise ChartSpecError(f"unsupported chart type {chart_type!r}")

    return {"data": data, "layout": _layout(spec)}


def _xy_traces(
    df: pd.DataFrame,
    spec: dict[str, Any],
    *,
    trace_type: str,
    mode: str | None = None,
    fill: str | None = None,
) -> list[dict[str, Any]]:
    x = _require_field(spec, "x", spec["type"])
    y = _require_field(spec, "y", spec["type"])
    color = spec.get("color")
    _require_columns(df, [column for column in (x, y, color) if column])

    traces: list[dict[str, Any]] = []
    groups = _groups(df, color)
    for name, group in groups:
        trace: dict[str, Any] = {
            "type": trace_type,
            "x": _series_values(group[x]),
            "y": _series_values(group[y]),
        }
        if mode:
            trace["mode"] = mode
        if fill:
            trace["fill"] = fill
        if name is not None:
            trace["name"] = str(name)
        traces.append(trace)
    return traces


def _pie_trace(df: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    names = spec.get("names") or spec.get("x")
    values = spec.get("values") or spec.get("y")
    if not names or not values:
        raise ChartSpecError("pie charts require 'x'/'names' and 'y'/'values' fields")
    _require_columns(df, [names, values])
    return {
        "type": "pie",
        "labels": _series_values(df[names]),
        "values": _series_values(df[values]),
    }


def _histogram_traces(df: pd.DataFrame, spec: dict[str, Any]) -> list[dict[str, Any]]:
    x = _require_field(spec, "x", "histogram")
    color = spec.get("color")
    _require_columns(df, [column for column in (x, color) if column])

    traces: list[dict[str, Any]] = []
    for name, group in _groups(df, color):
        trace: dict[str, Any] = {"type": "histogram", "x": _series_values(group[x])}
        if "nbins" in spec:
            trace["nbinsx"] = spec["nbins"]
        if name is not None:
            trace["name"] = str(name)
        traces.append(trace)
    return traces


def _box_traces(df: pd.DataFrame, spec: dict[str, Any]) -> list[dict[str, Any]]:
    y = _require_field(spec, "y", "box")
    x = spec.get("x")
    color = spec.get("color")
    _require_columns(df, [column for column in (x, y, color) if column])

    traces: list[dict[str, Any]] = []
    for name, group in _groups(df, color):
        trace: dict[str, Any] = {"type": "box", "y": _series_values(group[y])}
        if x:
            trace["x"] = _series_values(group[x])
        if name is not None:
            trace["name"] = str(name)
        traces.append(trace)
    return traces


def _heatmap_trace(df: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    x = _require_field(spec, "x", "heatmap")
    y = _require_field(spec, "y", "heatmap")
    z = spec.get("z") or spec.get("color")
    if not z:
        raise ChartSpecError("heatmap charts require 'z' or 'color' as the value column")
    _require_columns(df, [x, y, z])
    pivot = pd.pivot_table(df, index=y, columns=x, values=z, aggfunc=spec.get("aggfunc", "mean"))
    return {
        "type": "heatmap",
        "x": [_jsonable_value(value) for value in pivot.columns.tolist()],
        "y": [_jsonable_value(value) for value in pivot.index.tolist()],
        "z": [[_jsonable_value(value) for value in row] for row in pivot.to_numpy().tolist()],
        "colorscale": spec.get("colorscale", "Viridis"),
    }


def _table_trace(df: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    columns = spec.get("columns") or list(map(str, df.columns))
    _require_columns(df, columns)
    max_rows = spec.get("max_rows", 100)
    frame = df.loc[:, columns].head(max_rows)
    return {
        "type": "table",
        "header": {"values": list(columns)},
        "cells": {"values": [_series_values(frame[column]) for column in columns]},
    }


def _metric_trace(df: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    if "value" in spec and not isinstance(spec["value"], str):
        value = spec["value"]
        label = spec.get("title", "Metric")
    else:
        column = spec.get("value") if isinstance(spec.get("value"), str) else spec.get("y")
        if not column:
            numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
            if not numeric_columns:
                raise ChartSpecError("metric charts require 'y'/'value' or at least one numeric column")
            column = numeric_columns[0]
        _require_columns(df, [column])
        value = _metric_value(df[column], spec.get("aggregate"))
        label = spec.get("title") or str(column)

    if not isinstance(value, numbers.Number) or isinstance(value, bool):
        raise ChartSpecError("metric chart value must be numeric")
    return {
        "type": "indicator",
        "mode": "number",
        "value": _jsonable_value(value),
        "title": {"text": label},
    }


def _metric_value(series: pd.Series, aggregate: str | None) -> Any:
    clean = series.dropna()
    if aggregate is None:
        return clean.iloc[-1] if len(clean) else None
    if aggregate == "sum":
        return clean.sum()
    if aggregate == "mean":
        return clean.mean()
    if aggregate == "median":
        return clean.median()
    if aggregate == "min":
        return clean.min()
    if aggregate == "max":
        return clean.max()
    if aggregate == "count":
        return clean.count()
    if aggregate == "nunique":
        return clean.nunique()
    if aggregate == "first":
        return clean.iloc[0] if len(clean) else None
    if aggregate == "last":
        return clean.iloc[-1] if len(clean) else None
    raise ChartSpecError(f"unsupported metric aggregate {aggregate!r}")


def _groups(df: pd.DataFrame, color: str | None) -> list[tuple[Any | None, pd.DataFrame]]:
    if not color:
        return [(None, df)]
    return list(df.groupby(color, dropna=False, sort=False))


def _layout(spec: dict[str, Any]) -> dict[str, Any]:
    layout: dict[str, Any] = {"template": "plotly_white"}
    if spec.get("title"):
        layout["title"] = {"text": spec["title"]}
    if spec.get("x") and spec["type"] not in {"pie", "table", "metric"}:
        layout["xaxis"] = {"title": {"text": spec["x"]}}
    if spec.get("y") and spec["type"] not in {"pie", "table", "metric"}:
        layout["yaxis"] = {"title": {"text": spec["y"]}}
    if spec["type"] == "histogram" and spec.get("barmode"):
        layout["barmode"] = spec["barmode"]
    elif spec.get("color") and spec["type"] in {"bar", "histogram", "box"}:
        layout["barmode"] = spec.get("barmode", "group")
    return layout


def _require_field(spec: dict[str, Any], field: str, chart_type: str) -> str:
    value = spec.get(field)
    if not isinstance(value, str) or not value:
        raise ChartSpecError(f"{chart_type} charts require non-empty field {field!r}")
    return value


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ChartSpecError(
            f"chart references missing column(s) {missing}; available columns: {list(map(str, df.columns))}"
        )


def _series_values(series: pd.Series) -> list[Any]:
    return [_jsonable_value(value) for value in series.tolist()]


def _jsonable_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value
