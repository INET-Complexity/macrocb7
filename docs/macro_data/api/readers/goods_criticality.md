# GoodsCriticalityReader

The `GoodsCriticalityReader` loads an industry-by-industry **goods criticality matrix** used by firm production. It complements input-output tables: ICIO says how much of each input is used; criticality says whether that input can bind output.

Source: UK_2020.csv is a sector-reclassified version of the IHS Markit criticality matrix for the UK in 2020. The matrix is based on the IHS Markit results from the paper "[Forecasting the propagation of pandemic shocks with a dynamic input-output model](https://zenodo.org/records/7113762)". Its entire numerical content can be reproduced from IHS_Markit_results_compact.csv by dropping T and duplicating the combined R_S sector as separate R and S sectors. No additional criticality survey data are required for this transformation.


`DataReaders.from_raw_data` always loads a single file:

```text
{raw_data_path}/ihs_markit_goods_criticality/UK_2020.csv
```

## Economic meaning

Rows are **demand** industries, columns are **supply** industries. Cell `(i, j)` is how essential supplier `j` is as an input into industry `i`:

| Value | Meaning in production |
| --- | --- |
| `1.0` | Fully critical. Shortage of `j` caps `i`'s output (Leontief bottleneck). |
| `0.5` | Important. Binding under some production rules. |
| `0.0` | Non-critical. Treated as optional; does not constrain output. |

`DataWrapper` copies `readers.goods_criticality.criticality_matrix` into each `SyntheticCountry`. Firm production then ignores cells equal to `0` (constraint set to infinity). `CriticalLeontief` only treats cells equal to `1` as binding.

## Aggregation

`from_csv` reads the CSV (`header=0`, `index_col=0`) and calls `aggregate`.

`aggregate` maps every index and column label to its first character (NACE section). Exact labels `"R"` and `"S"` are remapped to `"R_S"`. An already-merged `"r_s"` / `"R_S"` is **not** that special case: it becomes `"r"` / `"R"`.

When several fine-grained cells map to the same `(Demand, Supply)` pair, the reader takes the **max**. If any sub-industry link is critical, the aggregated link stays critical.

The result is a square DataFrame with `index.name = "Demand"` and `columns.name = "Supply"`, stored as `criticality_matrix`.

## Factory methods

### from_csv

```python
@classmethod
def from_csv(cls, path: Path | str) -> GoodsCriticalityReader
```

**Parameters:**

- `path` (`Path | str`): Path to a square criticality CSV

**Returns:**

- `GoodsCriticalityReader` with aggregated `criticality_matrix`

### aggregate

```python
@staticmethod
def aggregate(df: pd.DataFrame) -> pd.DataFrame
```

**Parameters:**

- `df` (`pd.DataFrame`): Fine-grained criticality matrix (demand × supply)

**Returns:**

- Section-level matrix after first-letter mapping and max aggregation

## Usage example

```python
from pathlib import Path
from macro_data.readers.criticality_data.goods_criticality_reader import (
    GoodsCriticalityReader,
)
from macro_data.readers.default_readers import DataReaders

reader = GoodsCriticalityReader.from_csv(
    Path("path/to/raw/data/ihs_markit_goods_criticality/UK_2020.csv")
)
matrix = reader.criticality_matrix  # Demand × Supply

readers = DataReaders.from_raw_data(...)
matrix = readers.goods_criticality.criticality_matrix
```

::: macro_data.readers.criticality_data.goods_criticality_reader
    options:
        members:
            - GoodsCriticalityReader
            - from_csv
            - aggregate
