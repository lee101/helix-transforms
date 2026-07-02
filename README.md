# helix-transforms

Declarative, storable pandas dataframe transformations and chart specs.

`helix-transforms` lets you store a dataset URL, an ordered transformation spec, and a chart spec as plain JSON-compatible data, then replay them in Python or export them as runnable notebook artifacts. The core library is pure pandas and does not call LLMs.

## Install

```bash
pip install helix-transforms
```

```bash
uv add helix-transforms
```

Optional extras:

```bash
pip install "helix-transforms[charts,notebook]"
```

## Local Development

```bash
uv sync
uv run pytest
```

## Quickstart

```python
import pandas as pd
from helix_transforms import apply_spec, export_ipynb, to_plotly

df = pd.DataFrame(
    {
        "region": ["APAC", "APAC", "EMEA"],
        "date": ["2026-01-01", "2026-01-02", "2026-01-01"],
        "revenue": [100, 125, 90],
        "cost": [60, 70, 50],
    }
)

transform_spec = [
    {"op": "derive", "name": "profit", "expr": "revenue - cost"},
    {"op": "filter", "column": "profit", "operator": ">", "value": 30},
    {"op": "groupby_agg", "by": "region", "aggs": {"profit": ["sum", "mean"]}},
    {"op": "sort", "by": "profit_sum", "ascending": False},
]

chart_spec = {
    "type": "bar",
    "x": "region",
    "y": "profit_sum",
    "title": "Profit by region",
}

result = apply_spec(df, transform_spec)
figure_dict = to_plotly(result, chart_spec)
notebook = export_ipynb("s3://example/revenue.csv", transform_spec, chart_spec, "Revenue analysis")
```

## Transform Spec

A `TransformSpec` is a JSON-serializable list of ordered step objects. Each step has an `op` and operation-specific parameters.

### Operations

| op | Parameters |
| --- | --- |
| `filter` | `column`, `operator`, `value` except `notnull` does not require `value`. Operators: `==`, `!=`, `>`, `>=`, `<`, `<=`, `contains`, `in`, `notnull`. |
| `select` | `columns`: list of column names. |
| `rename` | `mapping`: object mapping old column names to new names. |
| `derive` | `name`, `expr`: pandas expression evaluated with `DataFrame.eval`; `__`, `@`, imports, assignment, and statement separators are rejected. |
| `groupby_agg` | `by`: string or list of strings; `aggs`: object mapping column names to an aggregation function string or list. Allowed functions: `sum`, `mean`, `median`, `min`, `max`, `count`, `nunique`, `std`, `var`, `first`, `last`, `size`. |
| `pivot` | `index`, `columns`, `values`, optional `aggfunc` defaulting to `mean`. |
| `sort` | `by`: string or list; optional `ascending`: boolean or list of booleans, default `true`. |
| `limit` | `n`: non-negative integer. |
| `resample` | `on`: datetime column; `freq`: pandas frequency string; `aggs`: aggregation mapping. |
| `dropna` | Optional `subset` list and `how` of `any` or `all`. |
| `fillna` | Exactly one of `value` or `mapping`. |
| `sample` | Exactly one of `n` or `frac`; optional `seed`. |

### JSON Schema Shape

The runtime schema is available as `helix_transforms.TRANSFORM_SPEC_JSON_SCHEMA`. In compact form:

```json
{
  "type": "array",
  "items": {
    "type": "object",
    "required": ["op"],
    "properties": {
      "op": {
        "enum": [
          "derive",
          "dropna",
          "fillna",
          "filter",
          "groupby_agg",
          "limit",
          "pivot",
          "rename",
          "resample",
          "sample",
          "select",
          "sort"
        ]
      },
      "operator": {"enum": ["!=", "<", "<=", "==", ">", ">=", "contains", "in", "notnull"]},
      "columns": {"type": "array", "items": {"type": "string"}},
      "mapping": {"type": "object"},
      "by": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
      "aggs": {"type": "object"},
      "ascending": {"oneOf": [{"type": "boolean"}, {"type": "array", "items": {"type": "boolean"}}]}
    }
  }
}
```

## Chart Spec

Chart specs are JSON-compatible objects with `type` set to one of:

```text
bar, line, scatter, area, pie, histogram, box, heatmap, table, metric
```

Common fields are `x`, `y`, `color`, and `title`. Heatmaps use `x`, `y`, and `z` or `color` as the value column. Tables can pass `columns` and `max_rows`. Metrics use `y` or `value`, with optional `aggregate`.

`to_plotly(df, chart_spec)` returns a Plotly-compatible figure dictionary and does not import Plotly. Exported notebooks try to wrap that dictionary in `plotly.graph_objects.Figure` when Plotly is installed, otherwise they display the dictionary.
