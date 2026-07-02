"""Deterministic dataframe cleaning helpers."""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd


def get_column_statistics(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute basic statistics for each dataframe column."""

    stats: dict[str, dict[str, Any]] = {}
    for column in df.columns:
        series = df[column]
        column_stats: dict[str, Any] = {
            "missing_count": int(series.isna().sum()),
            "missing_percent": float(series.isna().mean() * 100),
            "dtype": str(series.dtype),
            "unique_count": int(series.nunique(dropna=True)),
            "unique_percent": float(series.nunique(dropna=True) / len(series) * 100)
            if len(series)
            else 0.0,
        }

        if pd.api.types.is_numeric_dtype(series):
            column_stats.update(
                {
                    "mean": float(series.mean()) if not series.isna().all() else None,
                    "median": float(series.median()) if not series.isna().all() else None,
                    "std": float(series.std()) if not series.isna().all() else None,
                    "min": float(series.min()) if not series.isna().all() else None,
                    "max": float(series.max()) if not series.isna().all() else None,
                }
            )
        elif pd.api.types.is_datetime64_any_dtype(series):
            column_stats["min_date"] = series.min().isoformat() if not series.isna().all() else None
            column_stats["max_date"] = series.max().isoformat() if not series.isna().all() else None
        elif pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            value_counts = series.value_counts(dropna=True).head(5).to_dict()
            column_stats["value_counts"] = {str(key): int(value) for key, value in value_counts.items()}
            lengths = series.dropna().astype(str).str.len()
            if not lengths.empty:
                column_stats["mean_length"] = float(lengths.mean())
                column_stats["max_length"] = int(lengths.max())

        stats[str(column)] = column_stats
    return stats


def impute_missing_values(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Fill missing values using median, median datetime, or mode by dtype."""

    result = df.copy()
    target_columns = _target_columns_with_missing(df, columns)
    for column in target_columns:
        series = df[column]
        missing_mask = series.isna()
        if not missing_mask.any():
            continue

        if pd.api.types.is_numeric_dtype(series):
            result.loc[missing_mask, column] = series.median()
        elif pd.api.types.is_datetime64_any_dtype(series):
            non_null = series.dropna()
            if not non_null.empty:
                result.loc[missing_mask, column] = non_null.median()
        else:
            non_null = series.dropna()
            if not non_null.empty:
                result.loc[missing_mask, column] = non_null.value_counts().index[0]
    return result


def fix_data_types(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Attempt conservative numeric, datetime, and boolean type conversions."""

    result = df.copy()
    target_columns = _target_columns(df, columns)
    for column in target_columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue

        numeric_series = pd.to_numeric(series, errors="coerce")
        if numeric_series.isna().sum() <= 0.3 * len(series):
            result[column] = numeric_series
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            datetime_series = pd.to_datetime(series, errors="coerce")
        if datetime_series.isna().sum() <= 0.3 * len(series):
            result[column] = datetime_series
            continue

        if series.dtype == "object":
            bool_map = {
                "True": True,
                "true": True,
                "yes": True,
                "y": True,
                "1": True,
                1: True,
                "False": False,
                "false": False,
                "no": False,
                "n": False,
                "0": False,
                0: False,
            }
            if set(series.dropna().unique()).issubset(bool_map):
                result[column] = series.map(bool_map)
    return result


def remove_duplicate_rows(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Remove duplicate rows, optionally considering a subset of columns."""

    subset = _target_columns(df, columns) if columns is not None else None
    if subset == []:
        subset = None
    return df.drop_duplicates(subset=subset, keep="first").copy()


def handle_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "flag",
) -> pd.DataFrame:
    """Flag, remove, or clip numeric outliers using the IQR rule."""

    if method not in {"flag", "remove", "clip"}:
        raise ValueError("method must be 'flag', 'remove', or 'clip'")

    target_columns = [
        column for column in _target_columns(df, columns) if pd.api.types.is_numeric_dtype(df[column])
    ]
    result = df.copy()
    masks: list[pd.Series] = []

    for column in target_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr):
            continue
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask = (df[column] < lower_bound) | (df[column] > upper_bound)
        masks.append(mask)

        if method == "flag":
            result[f"{column}_outlier"] = mask
        elif method == "clip":
            result[column] = result[column].clip(lower=lower_bound, upper=upper_bound)

    if method == "remove" and masks:
        combined = masks[0].copy()
        for mask in masks[1:]:
            combined = combined | mask
        result = result.loc[~combined].copy()
    return result


def clean_dataframe(
    df: pd.DataFrame,
    methods: list[str] | None = None,
    target_columns: list[str] | None = None,
    outlier_handling: str = "flag",
) -> pd.DataFrame:
    """Clean a dataframe using deterministic cleaning methods."""

    methods = methods or ["impute_missing", "remove_duplicates", "fix_types"]
    allowed_methods = {"impute_missing", "remove_duplicates", "fix_types", "handle_outliers"}
    unknown_methods = set(methods) - allowed_methods
    if unknown_methods:
        raise ValueError(f"unknown cleaning method(s): {sorted(unknown_methods)}")

    result = df.copy()
    before_stats = get_column_statistics(result)
    valid_target_columns = _target_columns(result, target_columns) if target_columns is not None else None

    for method in methods:
        if method == "impute_missing":
            result = impute_missing_values(result, valid_target_columns)
        elif method == "remove_duplicates":
            result = remove_duplicate_rows(result, valid_target_columns)
        elif method == "fix_types":
            result = fix_data_types(result, valid_target_columns)
        elif method == "handle_outliers":
            result = handle_outliers(result, valid_target_columns, outlier_handling)

    result.attrs["cleaning_methods"] = list(methods)
    result.attrs["target_columns"] = valid_target_columns
    result.attrs["before_stats"] = before_stats
    result.attrs["after_stats"] = get_column_statistics(result)
    result.attrs["rows_before"] = len(df)
    result.attrs["rows_after"] = len(result)
    result.attrs["cleaning_summary"] = {
        "missing_values_handled": "impute_missing" in methods,
        "duplicates_removed": "remove_duplicates" in methods and len(df) > len(result),
        "types_fixed": "fix_types" in methods,
        "outliers_handled": "handle_outliers" in methods,
        "outlier_method": outlier_handling if "handle_outliers" in methods else None,
    }
    return result


def _target_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    if columns is None:
        return df.columns.tolist()
    return [column for column in columns if column in df.columns]


def _target_columns_with_missing(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    candidates = _target_columns(df, columns)
    return [column for column in candidates if df[column].isna().any()]
