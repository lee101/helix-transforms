"""Execute declarative transformation specs against pandas DataFrames."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .spec import TransformSpec, TransformSpecError, validate_spec


class TransformApplyError(ValueError):
    """Raised when a valid spec cannot be applied to a particular dataframe."""


_ASSIGNMENT_RE = re.compile(r"(?<![!<>=])=(?!=)")
_FORBIDDEN_EXPR_TOKENS = (
    "__",
    "@",
    ";",
    "\n",
    "\r",
    "import",
    "lambda",
    "exec",
    "eval",
    "open",
    "globals",
    "locals",
)


def apply_spec(
    df: pd.DataFrame, spec: TransformSpec | list[dict[str, Any]] | dict[str, Any]
) -> pd.DataFrame:
    """Apply a TransformSpec to ``df`` and return a new DataFrame.

    The input DataFrame is never modified in place. Specs are validated before
    execution, then each step performs dataframe-specific checks such as column
    existence.
    """

    try:
        steps = validate_spec(spec)
    except TransformSpecError:
        raise
    except Exception as exc:  # pragma: no cover - defensive guard
        raise TransformSpecError(f"invalid TransformSpec: {exc}") from exc

    result = df.copy()
    for index, step in enumerate(steps):
        op = step["op"]
        try:
            if op == "filter":
                result = _apply_filter(result, step, index)
            elif op == "select":
                result = _apply_select(result, step, index)
            elif op == "rename":
                result = _apply_rename(result, step, index)
            elif op == "derive":
                result = _apply_derive(result, step, index)
            elif op == "groupby_agg":
                result = _apply_groupby_agg(result, step, index)
            elif op == "pivot":
                result = _apply_pivot(result, step, index)
            elif op == "sort":
                result = _apply_sort(result, step, index)
            elif op == "limit":
                result = result.head(step["n"]).copy()
            elif op == "resample":
                result = _apply_resample(result, step, index)
            elif op == "dropna":
                result = _apply_dropna(result, step, index)
            elif op == "fillna":
                result = _apply_fillna(result, step, index)
            elif op == "sample":
                result = result.sample(
                    n=step.get("n"), frac=step.get("frac"), random_state=step.get("seed")
                ).copy()
            else:  # pragma: no cover - validate_spec prevents this
                raise TransformApplyError(f"step {index} unsupported op {op!r}")
        except TransformApplyError:
            raise
        except Exception as exc:
            raise TransformApplyError(f"step {index} {op} failed: {exc}") from exc
    return result


def _apply_filter(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    column = step["column"]
    _require_columns(df, [column], index, "filter")
    operator = step["operator"]
    series = df[column]

    if operator == "notnull":
        mask = series.notna()
    elif operator == "==":
        value = step["value"]
        mask = series.isna() if value is None else series == value
    elif operator == "!=":
        value = step["value"]
        mask = series.notna() if value is None else series != value
    elif operator == ">":
        mask = series > step["value"]
    elif operator == ">=":
        mask = series >= step["value"]
    elif operator == "<":
        mask = series < step["value"]
    elif operator == "<=":
        mask = series <= step["value"]
    elif operator == "contains":
        mask = series.astype("string").str.contains(str(step["value"]), regex=False, na=False)
    elif operator == "in":
        mask = series.isin(step["value"])
    else:  # pragma: no cover - validate_spec prevents this
        raise TransformApplyError(f"step {index} filter has unsupported operator {operator!r}")
    return df.loc[mask].copy()


def _apply_select(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    columns = step["columns"]
    _require_columns(df, columns, index, "select")
    return df.loc[:, columns].copy()


def _apply_rename(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    mapping = step["mapping"]
    _require_columns(df, list(mapping), index, "rename")
    return df.rename(columns=mapping).copy()


def _apply_derive(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    name = step["name"]
    expr = step["expr"]
    _validate_derive_expr(expr, index)

    result = df.copy()
    first_error: Exception | None = None
    for engine in ("numexpr", "python"):
        try:
            result[name] = result.eval(expr, engine=engine, parser="pandas")
            return result
        except Exception as exc:
            if first_error is None:
                first_error = exc
    raise TransformApplyError(f"step {index} derive expression {expr!r} failed: {first_error}")


def _apply_groupby_agg(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    by = step["by"]
    by_columns = [by] if isinstance(by, str) else by
    aggs = step["aggs"]
    _require_columns(df, by_columns + list(aggs), index, "groupby_agg")

    result = df.groupby(by_columns, dropna=False).agg(aggs).reset_index()
    return _flatten_columns(result)


def _apply_pivot(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    _require_columns(df, [step["index"], step["columns"], step["values"]], index, "pivot")
    result = pd.pivot_table(
        df,
        index=step["index"],
        columns=step["columns"],
        values=step["values"],
        aggfunc=step["aggfunc"],
    ).reset_index()
    return _flatten_columns(result)


def _apply_sort(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    by = step["by"]
    by_columns = [by] if isinstance(by, str) else by
    _require_columns(df, by_columns, index, "sort")
    return df.sort_values(by=by, ascending=step["ascending"]).copy()


def _apply_resample(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    on = step["on"]
    aggs = step["aggs"]
    _require_columns(df, [on] + list(aggs), index, "resample")

    result = df.copy()
    result[on] = pd.to_datetime(result[on], errors="coerce")
    if result[on].isna().all():
        raise TransformApplyError(f"step {index} resample could not parse column {on!r} as datetimes")

    result = result.set_index(on).resample(step["freq"]).agg(aggs).reset_index()
    return _flatten_columns(result)


def _apply_dropna(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    subset = step.get("subset")
    if subset is not None:
        _require_columns(df, subset, index, "dropna")
    return df.dropna(subset=subset, how=step["how"]).copy()


def _apply_fillna(df: pd.DataFrame, step: dict[str, Any], index: int) -> pd.DataFrame:
    if "mapping" in step:
        _require_columns(df, list(step["mapping"]), index, "fillna")
        return df.fillna(step["mapping"]).copy()
    return df.fillna(step["value"]).copy()


def _validate_derive_expr(expr: str, index: int) -> None:
    lowered = expr.lower()
    for token in _FORBIDDEN_EXPR_TOKENS:
        if token in lowered:
            raise TransformApplyError(f"step {index} derive expression contains forbidden token {token!r}")
    if _ASSIGNMENT_RE.search(expr):
        raise TransformApplyError(f"step {index} derive expression must not contain assignment")


def _require_columns(df: pd.DataFrame, columns: list[str], index: int, op: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        available = list(map(str, df.columns))
        raise TransformApplyError(
            f"step {index} {op} references missing column(s) {missing}; available columns: {available}"
        )


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = [
            "_".join(str(part) for part in column if str(part) != "") for column in result.columns
        ]
    else:
        result.columns = [str(column) for column in result.columns]
    return result
