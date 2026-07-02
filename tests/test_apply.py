import pandas as pd
import pytest

from helix_transforms import TransformSpec, TransformSpecError, apply_spec
from helix_transforms.apply import TransformApplyError


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "region": ["APAC", "APAC", "EMEA", "AMER"],
            "category": ["A", "B", "A", None],
            "sales": [10.0, 20.0, 15.0, None],
            "cost": [5.0, 11.0, 7.0, 3.0],
            "date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03"]),
        }
    )


@pytest.mark.parametrize(
    ("operator", "value", "expected_sales"),
    [
        ("==", "APAC", [10.0, 20.0]),
        ("!=", "APAC", [15.0, None]),
        ("in", ["APAC", "EMEA"], [10.0, 20.0, 15.0]),
    ],
)
def test_filter_equality_membership_ops(df, operator, value, expected_sales):
    result = apply_spec(df, [{"op": "filter", "column": "region", "operator": operator, "value": value}])
    actual = result["sales"].tolist()
    assert len(actual) == len(expected_sales)
    for actual_value, expected_value in zip(actual, expected_sales, strict=True):
        if expected_value is None:
            assert pd.isna(actual_value)
        else:
            assert actual_value == expected_value


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        (">", 12, [20.0, 15.0]),
        (">=", 15, [20.0, 15.0]),
        ("<", 7, [5.0, 3.0]),
        ("<=", 5, [5.0, 3.0]),
    ],
)
def test_filter_comparison_ops(df, operator, value, expected):
    column = "sales" if operator in {">", ">="} else "cost"
    result = apply_spec(df, [{"op": "filter", "column": column, "operator": operator, "value": value}])
    assert result[column].tolist() == expected


def test_filter_contains_and_notnull(df):
    contains = apply_spec(
        df,
        [{"op": "filter", "column": "category", "operator": "contains", "value": "A"}],
    )
    assert contains["region"].tolist() == ["APAC", "EMEA"]

    notnull = apply_spec(df, [{"op": "filter", "column": "sales", "operator": "notnull"}])
    assert notnull["sales"].tolist() == [10.0, 20.0, 15.0]


def test_select_rename_and_derive(df):
    result = apply_spec(
        df,
        [
            {"op": "derive", "name": "profit", "expr": "sales - cost"},
            {"op": "select", "columns": ["region", "profit"]},
            {"op": "rename", "mapping": {"profit": "margin"}},
        ],
    )
    assert result.columns.tolist() == ["region", "margin"]
    assert result["margin"].tolist()[:3] == [5.0, 9.0, 8.0]


def test_groupby_agg_flattens_multiindex_columns(df):
    result = apply_spec(
        df,
        [{"op": "groupby_agg", "by": "region", "aggs": {"sales": ["sum", "mean"], "cost": "max"}}],
    ).sort_values("region")

    assert result.columns.tolist() == ["region", "sales_sum", "sales_mean", "cost_max"]
    apac = result[result["region"] == "APAC"].iloc[0]
    assert apac["sales_sum"] == 30.0
    assert apac["sales_mean"] == 15.0
    assert apac["cost_max"] == 11.0


def test_pivot(df):
    result = apply_spec(
        df.dropna(subset=["category"]),
        [{"op": "pivot", "index": "region", "columns": "category", "values": "sales", "aggfunc": "sum"}],
    )
    apac = result[result["region"] == "APAC"].iloc[0]
    assert apac["A"] == 10.0
    assert apac["B"] == 20.0


def test_sort_and_limit(df):
    result = apply_spec(
        df,
        [
            {"op": "sort", "by": "sales", "ascending": False},
            {"op": "limit", "n": 2},
        ],
    )
    assert result["sales"].tolist() == [20.0, 15.0]


def test_resample(df):
    result = apply_spec(
        df,
        [{"op": "resample", "on": "date", "freq": "D", "aggs": {"sales": "sum", "cost": ["mean", "max"]}}],
    )
    assert result.columns.tolist() == ["date", "sales_sum", "cost_mean", "cost_max"]
    assert result["sales_sum"].tolist() == [30.0, 15.0, 0.0]


def test_dropna_and_fillna(df):
    dropped = apply_spec(df, [{"op": "dropna", "subset": ["sales"]}])
    assert len(dropped) == 3

    filled = apply_spec(df, [{"op": "fillna", "mapping": {"sales": 0, "category": "unknown"}}])
    assert filled["sales"].tolist() == [10.0, 20.0, 15.0, 0.0]
    assert filled["category"].tolist()[-1] == "unknown"

    scalar = apply_spec(df[["category"]], [{"op": "fillna", "value": "missing"}])
    assert scalar["category"].tolist()[-1] == "missing"


def test_sample_n_and_frac_are_seeded(df):
    spec = [{"op": "sample", "n": 2, "seed": 7}]
    first = apply_spec(df, spec)
    second = apply_spec(df, spec)
    assert first.index.tolist() == second.index.tolist()
    assert len(first) == 2

    frac = apply_spec(df, [{"op": "sample", "frac": 0.5, "seed": 7}])
    assert len(frac) == 2


def test_transform_spec_json_roundtrip(df):
    spec = TransformSpec([{"op": "limit", "n": 1}])
    restored = TransformSpec.from_json(spec.to_json())
    result = apply_spec(df, restored)
    assert len(result) == 1


def test_bad_op_has_clear_validation_error():
    with pytest.raises(TransformSpecError, match="unsupported op"):
        apply_spec(pd.DataFrame({"x": [1]}), [{"op": "explode_everything"}])


def test_bad_column_has_clear_apply_error(df):
    with pytest.raises(TransformApplyError, match="missing column"):
        apply_spec(df, [{"op": "select", "columns": ["missing"]}])


def test_derive_rejects_forbidden_tokens(df):
    with pytest.raises(TransformSpecError, match="must not contain '__'"):
        apply_spec(df, [{"op": "derive", "name": "x", "expr": "__import__('os')"}])

    with pytest.raises(TransformApplyError, match="assignment"):
        apply_spec(df, [{"op": "derive", "name": "x", "expr": "sales = cost"}])
