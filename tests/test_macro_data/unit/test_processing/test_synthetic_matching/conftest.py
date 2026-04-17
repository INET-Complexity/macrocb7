"""Local pytest options so matching tests always emit INFO logs to the terminal."""

from __future__ import annotations


def pytest_configure(config) -> None:
    """Turn on pytest's live logging for this directory (housing_match_debug, _btl_allocation, etc.)."""
    opt = config.option
    if not getattr(opt, "log_cli", False):
        opt.log_cli = True
    opt.log_cli_level = "INFO"
    opt.log_cli_format = "%(levelname)s %(name)s: %(message)s"
    opt.log_cli_date_format = "%H:%M:%S"
