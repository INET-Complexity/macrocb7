"""WAS synthetic population tests. Run with ``pytest -s`` to see tenure, second-home, and BTL readouts.

Raw data directory resolution (same idea as ``test_was_reader.test_was_reader_with_real_data``):

1. Environment variable ``MACRO_TEST_RAW_DATA`` if set to an existing directory
   (full raw-data tree: ``hfcs/``, ``was/stata/``, ``eurostat/``, etc.).
2. Else ``macrocb7/inet-macro-dev/data/raw_data``.

``DataReaders`` expects HFCS files under ``hfcs/2017/`` (see ``default_readers``); the
bundled sample duplicates ``2014`` files into ``2017`` for that contract.
"""
from __future__ import annotations

import pandas as pd

from ..was_pipeline_helpers import build_synthetic_was_population_for_tests


def _log_tenure_outputs(hh: pd.DataFrame, label: str) -> None:
    """Print value counts for tenure and property-count columns (after ``from_readers``)."""
    tenure_cols = [
        "Tenure",
        "Tenure Status of the Main Residence",
        "Landlord",
    ]
    property_cols = [
        "Number of second homes",
        "number of buy to let properties",
    ]

    print(f"\n[{label}] tenure-related columns (n_households={len(hh)}):")
    for c in tenure_cols:
        if c not in hh.columns:
            print(f"  {c!r}: <missing>")
            continue
        s = pd.to_numeric(hh[c], errors="coerce")
        print(f"  {c!r} value_counts:")
        print(s.value_counts(dropna=False).sort_index())

    print(f"\n[{label}] second homes & BTL (counts per household):")
    for c in property_cols:
        if c not in hh.columns:
            print(f"  {c!r}: <missing>")
            continue
        s = pd.to_numeric(hh[c], errors="coerce").fillna(0).clip(lower=0)
        print(f"  {c!r} value_counts:")
        print(s.value_counts(dropna=False).sort_index())
        n_pos = int((s > 0).sum())
        print(f"    households with > 0: {n_pos} ({100.0 * n_pos / len(hh):.1f}%)")
        print(f"    sum(counts): {float(s.sum()):.0f}")


def test_synthetic_was_population_tenure_from_readers():
    """Build ``SyntheticWASPopulation`` from real WAS under ``was_path``; log tenure columns."""
    population = build_synthetic_was_population_for_tests()
    assert len(population.household_data) > 0
    assert "Tenure" in population.household_data.columns

    _log_tenure_outputs(population.household_data, "SyntheticWASPopulation.household_data")
