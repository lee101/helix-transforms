"""Deterministic dataframe aggregation helpers."""

from __future__ import annotations

import pandas as pd


def get_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric column names."""

    return df.select_dtypes(include=["number"]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame, *, max_integer_cardinality: int = 20) -> list[str]:
    """Return columns that are suitable for grouping."""

    categorical: list[str] = []
    for column in df.columns:
        series = df[column]
        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series)
        ):
            categorical.append(column)
        elif (
            pd.api.types.is_integer_dtype(series)
            and series.nunique(dropna=True) < max_integer_cardinality
        ):
            categorical.append(column)
    return categorical


def get_datetime_columns(df: pd.DataFrame) -> list[str]:
    """Return datetime-like column names."""

    return [
        column
        for column in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[column])
    ]


def get_default_agg_funcs(series: pd.Series) -> list[str]:
    """Return useful default aggregations for a series dtype."""

    if pd.api.types.is_numeric_dtype(series):
        return ["mean", "sum", "min", "max"]
    if pd.api.types.is_datetime64_any_dtype(series):
        return ["min", "max"]
    return ["count"]


def create_pivot_table(
    df: pd.DataFrame,
    pivot_values: dict[str, str],
    agg_funcs: list[str] | None = None,
) -> pd.DataFrame:
    """Create a pivot table, auto-filling missing parameters when possible."""

    if not isinstance(pivot_values, dict):
        raise ValueError("pivot_values must be a dictionary")

    funcs = agg_funcs or ["mean"]
    index_col = pivot_values.get("index")
    columns_col = pivot_values.get("columns")
    values_col = pivot_values.get("values")

    if not index_col:
        categorical_columns = get_categorical_columns(df)
        index_col = categorical_columns[0] if categorical_columns else str(df.columns[0])
    if index_col not in df.columns:
        raise ValueError(f"pivot index column {index_col!r} is not in the dataframe")

    if not columns_col:
        categorical_columns = [column for column in get_categorical_columns(df) if column != index_col]
        if not categorical_columns:
            return smart_aggregation(
                df,
                [index_col],
                agg_cols=[values_col] if values_col else None,
                agg_funcs=funcs,
            )
        columns_col = categorical_columns[0]
    if columns_col not in df.columns:
        raise ValueError(f"pivot columns column {columns_col!r} is not in the dataframe")

    if not values_col:
        numeric_columns = get_numeric_columns(df)
        values_col = numeric_columns[0] if numeric_columns else None

    if values_col is None:
        pivot = pd.pivot_table(df, index=index_col, columns=columns_col, aggfunc="count")
    else:
        if values_col not in df.columns:
            raise ValueError(f"pivot values column {values_col!r} is not in the dataframe")
        pivot = pd.pivot_table(
            df,
            index=index_col,
            columns=columns_col,
            values=values_col,
            aggfunc=funcs[0],
        )
    return _flatten_columns(pivot.reset_index())


def resample_time_series(
    df: pd.DataFrame,
    date_col: str,
    agg_cols: list[str],
    agg_funcs: list[str],
    time_freq: str,
) -> pd.DataFrame:
    """Resample a dataframe by a datetime column."""

    if date_col not in df.columns:
        raise ValueError(f"date column {date_col!r} is not in the dataframe")
    missing = [column for column in agg_cols if column not in df.columns]
    if missing:
        raise ValueError(f"aggregation column(s) {missing} are not in the dataframe")

    result = df.copy()
    result[date_col] = pd.to_datetime(result[date_col], errors="coerce")
    if result[date_col].isna().all():
        raise ValueError(f"could not convert {date_col!r} to datetime")

    agg_dict = {
        column: agg_funcs
        for column in agg_cols
        if pd.api.types.is_numeric_dtype(result[column])
    }
    if not agg_dict:
        raise ValueError("no numeric aggregation columns available for resampling")

    resampled = result.set_index(date_col).resample(time_freq).agg(agg_dict).reset_index()
    return _flatten_columns(resampled)


def smart_aggregation(
    df: pd.DataFrame,
    group_by_cols: list[str] | None = None,
    agg_cols: list[str] | None = None,
    agg_funcs: list[str] | None = None,
    include_count: bool = True,
    pivot: bool = False,
    pivot_values: dict[str, str] | None = None,
    time_freq: str | None = None,
) -> pd.DataFrame:
    """Perform a deterministic best-effort aggregation."""

    funcs = list(agg_funcs) if agg_funcs else None

    if pivot and pivot_values:
        return create_pivot_table(df, pivot_values, funcs)

    if time_freq:
        if not group_by_cols:
            datetime_columns = get_datetime_columns(df)
            group_by_cols = [datetime_columns[0]] if datetime_columns else None
        if group_by_cols and len(group_by_cols) == 1:
            date_col = group_by_cols[0]
            resolved_agg_cols = agg_cols or get_numeric_columns(df)
            return resample_time_series(df, date_col, resolved_agg_cols, funcs or ["mean"], time_freq)

    if not group_by_cols:
        categorical_columns = get_categorical_columns(df)
        if not categorical_columns:
            return df.copy()
        group_by_cols = [categorical_columns[0]]

    valid_group_cols = [column for column in group_by_cols if column in df.columns]
    if not valid_group_cols:
        return df.copy()

    resolved_agg_cols = agg_cols or [
        column for column in get_numeric_columns(df) if column not in valid_group_cols
    ]
    valid_agg_cols = [column for column in resolved_agg_cols if column in df.columns]
    if not valid_agg_cols:
        if include_count:
            return df.groupby(valid_group_cols, dropna=False).size().reset_index(name="count")
        return df.copy()

    agg_dict: dict[str, list[str]] = {}
    for column in valid_agg_cols:
        column_funcs = list(funcs) if funcs else get_default_agg_funcs(df[column])
        if include_count and "count" not in column_funcs:
            column_funcs.append("count")
        agg_dict[column] = column_funcs

    result = df.groupby(valid_group_cols, dropna=False).agg(agg_dict).reset_index()
    return _flatten_columns(result)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = [
            "_".join(str(part) for part in column if str(part) != "") for column in result.columns
        ]
    else:
        result.columns = [str(column) for column in result.columns]
    return result
