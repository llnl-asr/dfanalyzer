"""Library frames for tests, built as the analyzer builds them."""

import pandas as pd
from dftracer.utils import DataFrame, Series


def flat_view(index_name, index, **columns) -> DataFrame:
    """A library frame indexed by `index_name` with float64 `columns`, as the analyzer builds a flat view."""
    data = {index_name: Series(index)}
    data.update({name: Series(values, dtype="float64") for name, values in columns.items()})
    return DataFrame.from_dict(data).set_index([index_name])


def set_values(cell) -> list:
    """The values of a set cell, or of one value, as a list; a missing value is an empty list."""
    if isinstance(cell, (set, frozenset, list, tuple)):
        return [v.item() if hasattr(v, "item") else v for v in cell if not pd.isna(v)]
    return [] if pd.isna(cell) else [cell.item() if hasattr(cell, "item") else cell]
