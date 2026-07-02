"""Validation and serialization helpers for dataframe transformation specs."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class TransformSpecError(ValueError):
    """Raised when a transformation spec is malformed."""


FILTER_OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "contains", "in", "notnull"}
AGG_FUNCS = {
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "count",
    "nunique",
    "std",
    "var",
    "first",
    "last",
    "size",
}
PIVOT_AGG_FUNCS = AGG_FUNCS - {"size", "nunique"} | {"prod"}
OPS = {
    "filter",
    "select",
    "rename",
    "derive",
    "groupby_agg",
    "pivot",
    "sort",
    "limit",
    "resample",
    "dropna",
    "fillna",
    "sample",
}

TRANSFORM_SPEC_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Helix TransformSpec",
    "type": "array",
    "items": {
        "type": "object",
        "required": ["op"],
        "properties": {
            "op": {"enum": sorted(OPS)},
            "column": {"type": "string"},
            "operator": {"enum": sorted(FILTER_OPERATORS)},
            "value": {},
            "columns": {"type": "array", "items": {"type": "string"}},
            "mapping": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
            "name": {"type": "string"},
            "expr": {"type": "string"},
            "by": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                ]
            },
            "aggs": {
                "type": "object",
                "additionalProperties": {
                    "oneOf": [
                        {"type": "string", "enum": sorted(AGG_FUNCS)},
                        {
                            "type": "array",
                            "items": {"type": "string", "enum": sorted(AGG_FUNCS)},
                        },
                    ]
                },
            },
            "index": {"type": "string"},
            "aggfunc": {"type": "string", "enum": sorted(PIVOT_AGG_FUNCS)},
            "ascending": {
                "oneOf": [
                    {"type": "boolean"},
                    {"type": "array", "items": {"type": "boolean"}},
                ]
            },
            "n": {"type": "integer", "minimum": 0},
            "frac": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "seed": {"type": ["integer", "null"]},
            "on": {"type": "string"},
            "freq": {"type": "string"},
            "subset": {"type": "array", "items": {"type": "string"}},
            "how": {"enum": ["any", "all"]},
        },
        "additionalProperties": True,
    },
}


@dataclass(frozen=True)
class TransformSpec:
    """A JSON-serializable ordered list of dataframe transformation steps."""

    steps: Sequence[Mapping[str, Any]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(validate_spec(self.steps)))

    def __iter__(self):
        return iter(self.steps)

    def __len__(self) -> int:
        return len(self.steps)

    def to_list(self) -> list[dict[str, Any]]:
        """Return the spec as plain JSON-compatible dictionaries."""

        return [dict(step) for step in self.steps]

    def to_json(self, **kwargs: Any) -> str:
        """Serialize the spec to JSON."""

        return json.dumps(self.to_list(), **kwargs)

    @classmethod
    def from_json(cls, value: str) -> "TransformSpec":
        """Parse and validate a spec from JSON text."""

        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            raise TransformSpecError(f"invalid TransformSpec JSON: {exc}") from exc
        return cls(payload)


def validate_spec(spec: TransformSpec | Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate and normalize a transformation spec.

    The returned value is safe to serialize with ``json.dumps`` and contains only
    plain dictionaries, lists, strings, numbers, booleans, and null values.
    """

    if isinstance(spec, TransformSpec):
        return spec.to_list()

    if isinstance(spec, Mapping):
        if "steps" not in spec:
            raise TransformSpecError("TransformSpec mapping must contain a 'steps' list")
        spec = spec["steps"]  # type: ignore[assignment]

    if isinstance(spec, (str, bytes)) or not isinstance(spec, Sequence):
        raise TransformSpecError("TransformSpec must be a list of step objects")

    normalized = [_validate_step(step, index) for index, step in enumerate(spec)]
    try:
        json.dumps(normalized, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TransformSpecError(f"TransformSpec must be JSON serializable: {exc}") from exc
    return normalized


def _validate_step(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(step, Mapping):
        raise TransformSpecError(f"step {index} must be an object")

    op = step.get("op")
    if not isinstance(op, str) or not op:
        raise TransformSpecError(f"step {index} must contain a non-empty string 'op'")
    if op not in OPS:
        raise TransformSpecError(f"step {index} has unsupported op {op!r}; expected one of {sorted(OPS)}")

    if op == "filter":
        return _validate_filter(step, index)
    if op == "select":
        return _validate_select(step, index)
    if op == "rename":
        return _validate_rename(step, index)
    if op == "derive":
        return _validate_derive(step, index)
    if op == "groupby_agg":
        return _validate_groupby_agg(step, index)
    if op == "pivot":
        return _validate_pivot(step, index)
    if op == "sort":
        return _validate_sort(step, index)
    if op == "limit":
        return _validate_limit(step, index)
    if op == "resample":
        return _validate_resample(step, index)
    if op == "dropna":
        return _validate_dropna(step, index)
    if op == "fillna":
        return _validate_fillna(step, index)
    if op == "sample":
        return _validate_sample(step, index)

    raise AssertionError(f"unhandled op {op}")


def _validate_filter(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "column", "operator", "value"})
    column = _require_str(step, index, "column")
    operator = _require_str(step, index, "operator")
    if operator not in FILTER_OPERATORS:
        raise TransformSpecError(
            f"step {index} filter operator must be one of {sorted(FILTER_OPERATORS)}"
        )
    out = {"op": "filter", "column": column, "operator": operator}
    if operator == "notnull":
        if "value" in step:
            out["value"] = step["value"]
        return out
    if "value" not in step:
        raise TransformSpecError(f"step {index} filter with operator {operator!r} requires 'value'")
    if operator == "in" and not _is_list_like(step["value"]):
        raise TransformSpecError(f"step {index} filter operator 'in' requires value to be a list")
    out["value"] = list(step["value"]) if operator == "in" else step["value"]
    return out


def _validate_select(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "columns"})
    return {"op": "select", "columns": _require_str_list(step, index, "columns", allow_empty=False)}


def _validate_rename(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "mapping"})
    mapping = step.get("mapping")
    if not isinstance(mapping, Mapping) or not mapping:
        raise TransformSpecError(f"step {index} rename requires a non-empty 'mapping' object")
    normalized: dict[str, str] = {}
    for old, new in mapping.items():
        if not isinstance(old, str) or not old:
            raise TransformSpecError(f"step {index} rename mapping keys must be non-empty strings")
        if not isinstance(new, str) or not new:
            raise TransformSpecError(f"step {index} rename mapping values must be non-empty strings")
        normalized[old] = new
    return {"op": "rename", "mapping": normalized}


def _validate_derive(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "name", "expr"})
    name = _require_str(step, index, "name")
    expr = _require_str(step, index, "expr")
    if "__" in name or "__" in expr:
        raise TransformSpecError(f"step {index} derive name and expr must not contain '__'")
    return {"op": "derive", "name": name, "expr": expr}


def _validate_groupby_agg(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "by", "aggs"})
    return {
        "op": "groupby_agg",
        "by": _require_str_or_str_list(step, index, "by"),
        "aggs": _require_aggs(step, index, "aggs", AGG_FUNCS),
    }


def _validate_pivot(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "index", "columns", "values", "aggfunc"})
    aggfunc = step.get("aggfunc", "mean")
    if not isinstance(aggfunc, str) or aggfunc not in PIVOT_AGG_FUNCS:
        raise TransformSpecError(
            f"step {index} pivot aggfunc must be one of {sorted(PIVOT_AGG_FUNCS)}"
        )
    return {
        "op": "pivot",
        "index": _require_str(step, index, "index"),
        "columns": _require_str(step, index, "columns"),
        "values": _require_str(step, index, "values"),
        "aggfunc": aggfunc,
    }


def _validate_sort(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "by", "ascending"})
    by = _require_str_or_str_list(step, index, "by")
    ascending = step.get("ascending", True)
    if isinstance(ascending, bool):
        normalized_ascending: bool | list[bool] = ascending
    elif _is_list_like(ascending) and all(isinstance(item, bool) for item in ascending):
        normalized_ascending = list(ascending)
        by_len = 1 if isinstance(by, str) else len(by)
        if len(normalized_ascending) != by_len:
            raise TransformSpecError(
                f"step {index} sort ascending list must match the number of sort columns"
            )
    else:
        raise TransformSpecError(f"step {index} sort 'ascending' must be a boolean or list of booleans")
    return {"op": "sort", "by": by, "ascending": normalized_ascending}


def _validate_limit(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "n"})
    n = step.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise TransformSpecError(f"step {index} limit requires non-negative integer 'n'")
    return {"op": "limit", "n": n}


def _validate_resample(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "on", "freq", "aggs"})
    return {
        "op": "resample",
        "on": _require_str(step, index, "on"),
        "freq": _require_str(step, index, "freq"),
        "aggs": _require_aggs(step, index, "aggs", AGG_FUNCS),
    }


def _validate_dropna(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "subset", "how"})
    out: dict[str, Any] = {"op": "dropna"}
    if "subset" in step:
        out["subset"] = _require_str_list(step, index, "subset", allow_empty=False)
    how = step.get("how", "any")
    if how not in {"any", "all"}:
        raise TransformSpecError(f"step {index} dropna 'how' must be 'any' or 'all'")
    out["how"] = how
    return out


def _validate_fillna(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "value", "mapping"})
    has_value = "value" in step
    has_mapping = "mapping" in step
    if has_value == has_mapping:
        raise TransformSpecError(f"step {index} fillna requires exactly one of 'value' or 'mapping'")
    if has_mapping:
        mapping = step["mapping"]
        if not isinstance(mapping, Mapping) or not mapping:
            raise TransformSpecError(f"step {index} fillna mapping must be a non-empty object")
        normalized = {}
        for column, value in mapping.items():
            if not isinstance(column, str) or not column:
                raise TransformSpecError(f"step {index} fillna mapping keys must be non-empty strings")
            normalized[column] = value
        return {"op": "fillna", "mapping": normalized}
    return {"op": "fillna", "value": step["value"]}


def _validate_sample(step: Mapping[str, Any], index: int) -> dict[str, Any]:
    _reject_unknown(step, index, {"op", "n", "frac", "seed"})
    has_n = "n" in step
    has_frac = "frac" in step
    if has_n == has_frac:
        raise TransformSpecError(f"step {index} sample requires exactly one of 'n' or 'frac'")
    out: dict[str, Any] = {"op": "sample"}
    if has_n:
        n = step["n"]
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise TransformSpecError(f"step {index} sample 'n' must be a non-negative integer")
        out["n"] = n
    else:
        frac = step["frac"]
        if not isinstance(frac, (int, float)) or isinstance(frac, bool) or not (0 < frac <= 1):
            raise TransformSpecError(f"step {index} sample 'frac' must be a number in (0, 1]")
        out["frac"] = float(frac)
    if "seed" in step:
        seed = step["seed"]
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise TransformSpecError(f"step {index} sample 'seed' must be an integer or null")
        out["seed"] = seed
    return out


def _require_aggs(
    step: Mapping[str, Any], index: int, field: str, allowed_funcs: set[str]
) -> dict[str, str | list[str]]:
    aggs = step.get(field)
    if not isinstance(aggs, Mapping) or not aggs:
        raise TransformSpecError(f"step {index} {field!r} must be a non-empty object")

    normalized: dict[str, str | list[str]] = {}
    for column, funcs in aggs.items():
        if not isinstance(column, str) or not column:
            raise TransformSpecError(f"step {index} aggregation column names must be non-empty strings")
        if isinstance(funcs, str):
            _validate_agg_func(funcs, allowed_funcs, index)
            normalized[column] = funcs
        elif _is_list_like(funcs) and funcs and all(isinstance(func, str) for func in funcs):
            normalized_funcs = list(funcs)
            for func in normalized_funcs:
                _validate_agg_func(func, allowed_funcs, index)
            normalized[column] = normalized_funcs
        else:
            raise TransformSpecError(
                f"step {index} aggregation for column {column!r} must be a function string or list"
            )
    return normalized


def _validate_agg_func(func: str, allowed_funcs: set[str], index: int) -> None:
    if func not in allowed_funcs:
        raise TransformSpecError(
            f"step {index} aggregation function {func!r} is not allowed; expected one of {sorted(allowed_funcs)}"
        )


def _require_str(step: Mapping[str, Any], index: int, field: str) -> str:
    value = step.get(field)
    if not isinstance(value, str) or not value:
        raise TransformSpecError(f"step {index} requires non-empty string {field!r}")
    return value


def _require_str_or_str_list(step: Mapping[str, Any], index: int, field: str) -> str | list[str]:
    value = step.get(field)
    if isinstance(value, str) and value:
        return value
    return _require_str_list(step, index, field, allow_empty=False)


def _require_str_list(
    step: Mapping[str, Any], index: int, field: str, *, allow_empty: bool
) -> list[str]:
    value = step.get(field)
    if not _is_list_like(value):
        raise TransformSpecError(f"step {index} requires {field!r} to be a list of strings")
    normalized = list(value)
    if not allow_empty and not normalized:
        raise TransformSpecError(f"step {index} requires {field!r} to be non-empty")
    if not all(isinstance(item, str) and item for item in normalized):
        raise TransformSpecError(f"step {index} requires {field!r} to contain only non-empty strings")
    return normalized


def _reject_unknown(step: Mapping[str, Any], index: int, allowed: set[str]) -> None:
    unknown = set(step) - allowed
    if unknown:
        raise TransformSpecError(
            f"step {index} has unsupported parameter(s) for op {step.get('op')!r}: {sorted(unknown)}"
        )


def _is_list_like(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes))
