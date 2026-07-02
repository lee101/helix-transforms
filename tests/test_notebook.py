import json

import nbformat

from helix_transforms import export_ipynb, export_marimo


TRANSFORM_SPEC = [
    {"op": "filter", "column": "sales", "operator": ">", "value": 10},
    {"op": "groupby_agg", "by": "region", "aggs": {"sales": "sum"}},
]
CHART_SPEC = {"type": "bar", "x": "region", "y": "sales", "title": "Sales"}


def test_export_marimo_source_compiles():
    source = export_marimo("https://example.com/data.csv", TRANSFORM_SPEC, CHART_SPEC, "Sales notebook")
    compile(source, "generated_marimo.py", "exec")
    assert "helix-transforms" in source
    assert "apply_spec" in source
    assert "to_plotly" in source


def test_export_ipynb_is_valid_nbformat_v4():
    notebook = export_ipynb("https://example.com/data.csv", TRANSFORM_SPEC, CHART_SPEC, "Sales notebook")
    nbformat.validate(notebook)
    assert notebook["nbformat"] == 4
    assert notebook["cells"][0]["cell_type"] == "markdown"
    json.dumps(notebook)

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile(cell["source"], "<ipynb-cell>", "exec")
