"""Backward-compatibility shim for a retired population subclass.

``SyntheticWASPopulation`` (WAS = Wealth and Assets Survey) was consolidated
into :class:`SyntheticHFCSPopulation` and removed from the codebase, but some
older ``data.pkl`` files were pickled while it still existed. Unpickling looks
up classes by their original module path, so this module only needs to exist
and expose a class of the same name for those files to load.

This shim is not used to build new data: use ``SyntheticHFCSPopulation``
directly for that. It should be removed once no processed data referencing
the old class is still in use.
"""

from macro_data.processing.synthetic_population.hfcs_synthetic_population import (
    SyntheticHFCSPopulation,
)


class SyntheticWASPopulation(SyntheticHFCSPopulation):
    """Legacy alias kept only so pickles referencing this class can be loaded."""
