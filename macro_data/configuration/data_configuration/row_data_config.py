from pydantic import BaseModel


class ROWDataConfiguration(BaseModel):
    """
    Configuration for Rest of World (ROW) data generation.

    This class controls how the rest of world is modeled in terms of trade
    and economic interactions.

    Attributes:
        fit_imports (bool): Whether to fit a statistical model for imports
        fit_exports (bool): Whether to fit a statistical model for exports
        assume_one_exporter_by_industry (bool): Whether to assume one exporter per industry
    """

    fit_imports: bool = False
    fit_exports: bool = False
    assume_one_exporter_by_industry: bool = True
