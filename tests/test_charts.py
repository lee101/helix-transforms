import pandas as pd
import pytest

from helix_transforms import ChartSpec, ChartSpecError, to_plotly


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "day": ["Mon", "Tue", "Wed", "Thu"],
            "region": ["APAC", "APAC", "EMEA", "EMEA"],
            "sales": [10, 20, 15, 25],
            "cost": [5, 12, 8, 14],
            "score": [0.2, 0.4, 0.3, 0.8],
        }
    )


@pytest.mark.parametrize(
    ("spec", "trace_type"),
    [
        ({"type": "bar", "x": "day", "y": "sales"}, "bar"),
        ({"type": "line", "x": "day", "y": "sales"}, "scatter"),
        ({"type": "scatter", "x": "cost", "y": "sales"}, "scatter"),
        ({"type": "area", "x": "day", "y": "sales"}, "scatter"),
        ({"type": "pie", "x": "day", "y": "sales"}, "pie"),
        ({"type": "histogram", "x": "sales", "nbins": 4}, "histogram"),
        ({"type": "box", "y": "sales", "x": "region"}, "box"),
        ({"type": "heatmap", "x": "day", "y": "region", "z": "score"}, "heatmap"),
        ({"type": "table", "columns": ["day", "sales"]}, "table"),
        ({"type": "metric", "y": "sales", "aggregate": "sum"}, "indicator"),
    ],
)
def test_to_plotly_builds_supported_chart_types(df, spec, trace_type):
    figure = to_plotly(df, {**spec, "title": "Demo"})
    assert figure["data"][0]["type"] == trace_type
    assert figure["layout"]["title"]["text"] == "Demo"


def test_color_creates_grouped_traces(df):
    figure = to_plotly(df, {"type": "bar", "x": "day", "y": "sales", "color": "region"})
    assert [trace["name"] for trace in figure["data"]] == ["APAC", "EMEA"]
    assert figure["layout"]["barmode"] == "group"


def test_line_scatter_and_area_modes(df):
    assert to_plotly(df, {"type": "line", "x": "day", "y": "sales"})["data"][0]["mode"] == "lines"
    assert to_plotly(df, {"type": "scatter", "x": "cost", "y": "sales"})["data"][0]["mode"] == "markers"
    assert to_plotly(df, {"type": "area", "x": "day", "y": "sales"})["data"][0]["fill"] == "tozeroy"


def test_metric_can_use_literal_value(df):
    figure = to_plotly(df, {"type": "metric", "value": 42, "title": "Answer"})
    assert figure["data"][0]["value"] == 42
    assert figure["data"][0]["title"]["text"] == "Answer"


def test_chart_spec_json_roundtrip(df):
    spec = ChartSpec({"type": "histogram", "x": "sales"})
    restored = ChartSpec.from_json(spec.to_json())
    figure = to_plotly(df, restored)
    assert figure["data"][0]["type"] == "histogram"


def test_bad_chart_type_and_column_errors(df):
    with pytest.raises(ChartSpecError, match="chart type"):
        to_plotly(df, {"type": "radar", "x": "day", "y": "sales"})

    with pytest.raises(ChartSpecError, match="missing column"):
        to_plotly(df, {"type": "bar", "x": "day", "y": "missing"})
