import pandas as pd

from helix_transforms.toolkit import (
    clean_dataframe,
    get_categorical_columns,
    get_column_statistics,
    get_numeric_columns,
    handle_outliers,
    smart_aggregation,
)


def test_toolkit_column_helpers_and_statistics():
    df = pd.DataFrame({"group": ["a", "b", "a"], "value": [1, 2, 3], "flag": [True, False, True]})
    assert get_numeric_columns(df) == ["value"]
    assert set(get_categorical_columns(df)) == {"group", "value", "flag"}

    stats = get_column_statistics(df)
    assert stats["value"]["mean"] == 2.0
    assert stats["group"]["value_counts"]["a"] == 2


def test_smart_aggregation_defaults():
    df = pd.DataFrame({"group": ["a", "a", "b"], "value": [1, 3, 10]})
    result = smart_aggregation(df, group_by_cols=["group"], agg_cols=["value"], agg_funcs=["sum"])
    assert result.columns.tolist() == ["group", "value_sum", "value_count"]
    assert result.loc[result["group"] == "a", "value_sum"].iloc[0] == 4


def test_clean_dataframe_imputes_dedupes_and_fixes_types():
    df = pd.DataFrame(
        {
            "value": ["1", "2", None, "2"],
            "label": ["x", "y", None, "y"],
        }
    )
    result = clean_dataframe(df)
    assert len(result) == 2
    assert pd.api.types.is_numeric_dtype(result["value"])
    assert result.attrs["cleaning_summary"]["missing_values_handled"] is True


def test_handle_outliers_flag_and_clip():
    df = pd.DataFrame({"value": [10, 11, 12, 13, 100]})
    flagged = handle_outliers(df, method="flag")
    assert flagged["value_outlier"].tolist()[-1] is True

    clipped = handle_outliers(df, method="clip")
    assert clipped["value"].max() < 100
