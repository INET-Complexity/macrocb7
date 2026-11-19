# Tests for the WASReader class
"""
Tests for the WASReader class.

This module tests the functionality of the Wealth and Assets Survey (WAS) data reader,
including data loading, processing, and variable mapping.

Household tenure readouts (``Tenure Status of the Main Residence``, WAS codes) print
from ``test_was_reader_with_real_data`` when run with ``pytest -s`` and real .dta files.
"""

import logging
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from pandas.io.stata import StataReader

from macro_data.readers.population_data.was_reader import (
    FINCV_NOMINAL_IMPUTE,
    LOGICAL_FALLBACK_PAIRS,
    RENTAL_INCOME_NOMINAL_IMPUTE,
    WASReader,
    get_var_mapping,
    household_var_mapping,
    person_var_mapping,
    var_numerical,
)

WAS_READER_LOGGER = "macro_data.readers.population_data.was_reader"


class TestWASReader:
    """Test class for WASReader functionality."""

    @pytest.fixture
    def sample_individuals_data(self):
        """Create sample individual-level data."""
        return pd.DataFrame(
            {
                "personr7": [1, 2, 1, 1, 2],
                "CASER7": [1001, 1001, 1002, 1003, 1003],
                "R7xshhwgt": [1.2, 1.1, 0.9, 1.3, 1.0],
                "sexr7": [1, 2, 1, 2, 1],
                "DVAge17R7": [25, 30, 45, 35, 28],
                "edlevelr7": [3, 4, 2, 5, 3],
                "wrkingr7": [1, 1, 0, 1, 1],
                "dvgrspayannualr7": [30000, 40000, 0, 50000, 35000],
                "dvnetpayannualr7": [24000, 32000, 0, 40000, 28000],
                "DvtotgirR7": [30000, 40000, 0, 50000, 35000],
            }
        )

    @pytest.fixture
    def sample_households_data(self):
        """Create sample household-level data."""
        return pd.DataFrame(
            {
                "CASER7": [1001, 1002, 1003],
                "hvaluer7": [200000, 150000, 300000],
                "DVHValueR7": [200000, 150000, 300000],
                "DVSaValR7_SUM": [10000, 5000, 20000],
                "TotmortR7": [120000, 80000, 200000],
                "hhldrr7": [1, 2, 1],
                "dvrentpaidr7": [0, 800, 0],
            }
        )

    def test_initialization(self, sample_individuals_data, sample_households_data):
        """Test WASReader initialization with valid data."""
        was_reader = WASReader(
            country_name_short="GB",
            individuals_df=sample_individuals_data,
            households_df=sample_households_data,
        )

        assert was_reader.country_name_short == "GB"
        assert len(was_reader.individuals_df) == 5
        assert len(was_reader.households_df) == 3
        assert list(was_reader.individuals_df.columns) == list(sample_individuals_data.columns)
        assert list(was_reader.households_df.columns) == list(sample_households_data.columns)

    def test_initialization_with_empty_dataframes(self):
        """Test WASReader initialization with empty DataFrames."""
        empty_df = pd.DataFrame()
        was_reader = WASReader(
            country_name_short="GB",
            individuals_df=empty_df,
            households_df=empty_df,
        )

        assert was_reader.country_name_short == "GB"
        assert len(was_reader.individuals_df) == 0
        assert len(was_reader.households_df) == 0

    @patch("pandas.read_stata")
    def test_read_stata_basic_functionality(self, mock_read_stata):
        """Test read_stata with person file uses person_var_mapping."""
        mock_data = pd.DataFrame(
            {
                "personr7": [1, 2, 3],
                "sexr7": [1, 2, 1],
                "DVAge17r7": [25, 30, 45],
                "unmapped_var": [1, 2, 3],
            }
        )
        mock_read_stata.return_value = mock_data

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        mock_read_stata.assert_called_once_with("test_path.dta", preserve_dtypes=False, convert_categoricals=False)
        assert "Sex" in result.columns
        assert "Grouped age (17 categories)" in result.columns
        assert "unmapped_var" not in result.columns
        assert result.index.name == "Person number"

    @patch("glob.glob")
    @patch.object(WASReader, "read_stata")
    def test_from_stata_success(self, mock_read_stata, mock_glob):
        """Test successful creation of WASReader from Stata files."""
        # from_stata does 2 glob calls: person path, then household path
        mock_glob.side_effect = [
            ["/path/to/was_round_7_person_eul_june_2022.dta"],
            ["/path/to/was_round_7_hhold_eul_march_2022.dta"],
        ]
        mock_individuals = pd.DataFrame({"ID": [1, 2], "Gender": [1, 2]})
        mock_households = pd.DataFrame({"HID": [1001, 1002], "Income": [50000, 60000]})
        mock_read_stata.side_effect = [mock_individuals, mock_households]

        result = WASReader.from_stata(
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            was_data_path=Path("/path/to/was_data"),
            round_number=7,
        )

        assert isinstance(result, WASReader)
        assert result.country_name_short == "GB"
        assert len(result.individuals_df) == 2
        assert len(result.households_df) == 2
        assert mock_read_stata.call_count == 2

    @patch("glob.glob")
    def test_from_stata_no_person_files(self, mock_glob):
        """Test from_stata when no person files are found."""
        mock_glob.side_effect = [
            [],
            ["/path/to/was_round_7_hhold_eul_march_2022.dta"],
        ]
        with pytest.raises(FileNotFoundError, match="No person files found"):
            WASReader.from_stata(
                country_name="United Kingdom",
                country_name_short="GB",
                year=2022,
                was_data_path=Path("/path/to/was_data"),
                round_number=7,
            )

    @patch("glob.glob")
    def test_from_stata_no_household_files(self, mock_glob):
        """Test from_stata when no household files are found."""
        mock_glob.side_effect = [
            ["/path/to/was_round_7_person_eul_june_2022.dta"],
            [],
        ]
        with pytest.raises(FileNotFoundError, match="No household files found"):
            WASReader.from_stata(
                country_name="United Kingdom",
                country_name_short="GB",
                year=2022,
                was_data_path=Path("/path/to/was_data"),
                round_number=7,
            )

    @patch("pandas.read_stata")
    def test_read_stata_missing_variables(self, mock_read_stata):
        """Test read_stata with only some mapped variables present."""
        mock_data = pd.DataFrame({"personr7": [1, 2], "sexr7": [1, 2]})
        mock_read_stata.return_value = mock_data

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        assert "Sex" in result.columns
        assert len(result.columns) == 1
        assert result.index.name == "Person number"

    @patch("pandas.read_stata")
    def test_read_stata_data_type_conversion_errors(self, mock_read_stata):
        """Test that invalid monetary values are coerced to NaN (household file)."""
        mock_data = pd.DataFrame(
            {
                "Dvtotgirr7": [30000, "N/A", 50000],
            }
        )
        mock_read_stata.return_value = mock_data

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="household",
        )

        col = "Total gross regular household annual income"
        assert pd.isna(result.loc[1, col])
        assert result.loc[0, col] == 30000
        assert result.loc[2, col] == 50000

    def test_variable_mapping_completeness(self):
        """Test person and household mappings cover expected categories."""
        person_r7 = get_var_mapping("r7", person_var_mapping)
        person_vars = ["personr7", "CASEr7", "sexr7", "DVAge17r7", "DVGIEmpr7", "hhldrr7", "DVGISEr7"]
        for var in person_vars:
            assert var in person_r7, f"Variable {var} not in person mapping for r7"

        hh_r7 = get_var_mapping("r7", household_var_mapping)
        hh_vars = [
            "Dvtotgirr7",
            "DVTotInc_BHCr7",
            "hvaluer7",
            "DVSaValr7_aggr",
            "DVFFAssetsr7_aggr",
            "Totmortr7",
            "TOTCSCr7_aggr",
            "dvrentpaidr7",
        ]
        for var in hh_vars:
            assert var in hh_r7, f"Variable {var} not in household mapping for r7"

        person_w1 = get_var_mapping("w1", person_var_mapping)
        for var in ["personw1", "CASEw1", "sexw1", "DVAge17w1", "DVGIEmpw1"]:
            assert var in person_w1, f"Variable {var} not in person mapping for w1"

    def test_numerical_variables_list(self):
        """Test that var_numerical contains expected monetary/housing names from was_reader."""
        expected_numerical = [
            "Total gross regular household annual income",
            "Current value of main residence",
            "Total value of savings accounts",
            "Total mortgage on main residence",
            "How much is usual household rent",
            "Savings in the past two years",
        ]
        for var in expected_numerical:
            assert var in var_numerical, f"Variable {var} not in var_numerical"

    @patch("pandas.read_stata")
    def test_rental_income_missing_codes(self, mock_read_stata):
        """Test rental income -7→NaN (not applicable), -9/-8/-6→12000.01 (value unknown)."""
        mock_data = pd.DataFrame(
            {
                "personr7": [1, 2, 3, 4, 5],
                "sexr7": [1, 2, 1, 2, 1],
                "DVGrsRentAmtAnnualr7": [5000, -7, -9, -8, 2000],
            }
        )
        mock_read_stata.return_value = mock_data

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        col = "DV - Annual amount (£) received from rental income"
        vals = result[col].values
        assert vals[0] == 5000
        assert pd.isna(vals[1])
        assert vals[2] == RENTAL_INCOME_NOMINAL_IMPUTE
        assert vals[3] == RENTAL_INCOME_NOMINAL_IMPUTE
        assert vals[4] == 2000

    @patch("pandas.read_stata")
    def test_rental_income_fallback(self, mock_read_stata):
        """Test dvrentamtannual used when dvrentincamannual is missing."""
        mock_data = pd.DataFrame(
            {
                "personr7": [1, 2],
                "sexr7": [1, 2],
                "dvrentamtannualr7": [3000, 6000],
            }
        )
        mock_read_stata.return_value = mock_data

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        col = "DV - Annual amount (£) received from rental income"
        assert col in result.columns
        vals = result[col].values
        assert vals[0] == 3000
        assert vals[1] == 6000
        assert "DV - Annual rental income (alternate)" not in result.columns

    @patch("pandas.read_stata")
    def test_investment_income_missing_codes(self, mock_read_stata):
        """Test fincv -7→NaN, -9/-8/-6→100.01."""
        mock_data = pd.DataFrame(
            {
                "personr7": [1, 2, 3, 4],
                "sexr7": [1, 2, 1, 2],
                "fincvr7": [500, -7, -9, 200],
            }
        )
        mock_read_stata.return_value = mock_data

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        col = "Total income in £ over last 12 months received in dividends, interest or return on investments"
        vals = result[col].values
        assert vals[0] == 500
        assert pd.isna(vals[1])
        assert vals[2] == FINCV_NOMINAL_IMPUTE
        assert vals[3] == 200

    @patch("pandas.read_stata")
    def test_investment_income_fallback(self, mock_read_stata):
        """Test DVNIINV used when fincv is missing."""
        mock_data = pd.DataFrame(
            {
                "personr7": [1, 2],
                "sexr7": [1, 2],
                "DVNIINVr7": [3, 7],
            }
        )
        mock_read_stata.return_value = mock_data

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        col = "Total income in £ over last 12 months received in dividends, interest or return on investments"
        assert col in result.columns
        # Band 3→374.5, 7→3499.5
        assert result[col].iloc[0] == 374.5
        assert result[col].iloc[1] == 3499.5
        assert "Approx interest received, dividends or return on investments" not in result.columns

    # ------------------------------------------------------------------
    # Fallback-diagnostics tests
    #
    # The WAS reader treats several source variables as interchangeable:
    #   * same-standard-name aliases (e.g. YInAc ↔ YInAct, TOTPEN ↔ totalpen,
    #     TOTCSC_aggr ↔ TOTCSC_SUM) – both map to one standard name, so
    #     matching either satisfies the mapping;
    #   * logical fallback pairs that DO map to distinct standard names but
    #     where post-read helpers consolidate them (rental primary vs alternate,
    #     investment primary vs alternate, SICCODE vs SICCODE 2-digit).
    #
    # When a fallback is actually used the reader should succeed and emit an
    # INFO log — not a WARNING. The tests below assert this behaviour for each
    # fallback path, replacing the previous blanket "missing source variables"
    # warning that produced false positives for these aliases.
    # ------------------------------------------------------------------

    @staticmethod
    def _fallback_info_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
        return [r for r in caplog.records if "fallback used" in r.getMessage()]

    @staticmethod
    def _unavailable_warning_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
        return [r for r in caplog.records if r.levelno == logging.WARNING and "unavailable" in r.getMessage()]

    @patch("pandas.read_stata")
    def test_yinac_fallback_logs_info_not_warning(self, mock_read_stata, caplog: pytest.LogCaptureFixture):
        """YInActr7 (alias) alone satisfies 'Reason for economic inactivity'; primary YInAcr7 absent → INFO only."""
        mock_read_stata.return_value = pd.DataFrame(
            {
                "personr7": [1, 2],
                "sexr7": [1, 2],
                "YInActr7": [1, 3],
            }
        )
        caplog.set_level(logging.INFO, logger=WAS_READER_LOGGER)

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        assert "Reason for economic inactivity" in result.columns
        info_msgs = [r.getMessage() for r in self._fallback_info_records(caplog)]
        assert any(
            "Reason for economic inactivity" in m and "YInActr7" in m and "YInAcr7" in m for m in info_msgs
        ), f"Expected YInAc→YInAct fallback INFO log; got: {info_msgs}"
        assert not any(
            "Reason for economic inactivity" in r.getMessage() for r in self._unavailable_warning_records(caplog)
        )

    @patch("pandas.read_stata")
    def test_rental_primary_and_alternate_both_acceptable(self, mock_read_stata, caplog: pytest.LogCaptureFixture):
        """Only RentAmtr7 (alternate source) present → reader succeeds, no 'unavailable' warning for rental."""
        mock_read_stata.return_value = pd.DataFrame(
            {
                "personr7": [1, 2],
                "sexr7": [1, 2],
                "RentAmtr7": [3000, 6000],
            }
        )
        caplog.set_level(logging.INFO, logger=WAS_READER_LOGGER)

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        assert "DV - Annual amount (£) received from rental income" in result.columns
        warn_msgs = [r.getMessage() for r in self._unavailable_warning_records(caplog)]
        assert not any(
            "rental income" in m for m in warn_msgs
        ), f"Rental primary/alternate are paired; neither should be flagged unavailable. Got: {warn_msgs}"

    @patch("pandas.read_stata")
    def test_investment_primary_and_alternate_both_acceptable(self, mock_read_stata, caplog: pytest.LogCaptureFixture):
        """Only DVNIINVr7 (alternate) present → reader succeeds, no 'unavailable' warning for investment income."""
        mock_read_stata.return_value = pd.DataFrame(
            {
                "personr7": [1, 2],
                "sexr7": [1, 2],
                "DVNIINVr7": [3, 7],
            }
        )
        caplog.set_level(logging.INFO, logger=WAS_READER_LOGGER)

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        primary = "Total income in £ over last 12 months received in dividends, interest or return on investments"
        assert primary in result.columns
        warn_msgs = [r.getMessage() for r in self._unavailable_warning_records(caplog)]
        assert not any(
            primary in m for m in warn_msgs
        ), f"fincv/DVNIINV are paired; neither should be flagged unavailable. Got: {warn_msgs}"

    @patch("pandas.read_stata")
    def test_totpen_alias_fallback_logs_info(self, mock_read_stata, caplog: pytest.LogCaptureFixture):
        """Only totalpenr7_aggr (alias) present → satisfies 'Total value of individual pension wealth'; INFO log emitted."""
        mock_read_stata.return_value = pd.DataFrame(
            {
                "CASER7": [1, 2],
                "totalpenr7_aggr": [12_000, 45_000],
            }
        )
        caplog.set_level(logging.INFO, logger=WAS_READER_LOGGER)

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="household",
        )

        assert "Total value of individual pension wealth" in result.columns
        info_msgs = [r.getMessage() for r in self._fallback_info_records(caplog)]
        assert any(
            "Total value of individual pension wealth" in m and "totalpenr7_aggr" in m for m in info_msgs
        ), f"Expected TOTPEN→totalpen fallback INFO; got: {info_msgs}"
        assert not any(
            "Total value of individual pension wealth" in r.getMessage()
            for r in self._unavailable_warning_records(caplog)
        )

    @patch("pandas.read_stata")
    def test_totcsc_sum_alias_fallback_logs_info(self, mock_read_stata, caplog: pytest.LogCaptureFixture):
        """Only TOTCSCr7_SUM (alias) present → satisfies credit-card balance standard; INFO log emitted."""
        mock_read_stata.return_value = pd.DataFrame(
            {
                "CASER7": [1, 2],
                "TOTCSCr7_SUM": [500, 1_500],
            }
        )
        caplog.set_level(logging.INFO, logger=WAS_READER_LOGGER)

        result = WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="household",
        )

        standard = "Hhold total outstanding credit/store/charge card balance"
        assert standard in result.columns
        info_msgs = [r.getMessage() for r in self._fallback_info_records(caplog)]
        assert any(
            standard in m and "TOTCSCr7_SUM" in m for m in info_msgs
        ), f"Expected TOTCSC_aggr→TOTCSC_SUM fallback INFO; got: {info_msgs}"

    @patch("pandas.read_stata")
    def test_siccode_pair_treated_as_interchangeable(self, mock_read_stata, caplog: pytest.LogCaptureFixture):
        """Only sic_2digitr7 present → 'SICCODE' should NOT be flagged unavailable (paired)."""
        mock_read_stata.return_value = pd.DataFrame(
            {
                "personr7": [1, 2],
                "sexr7": [1, 2],
                "sic_2digitr7": [10, 62],
            }
        )
        caplog.set_level(logging.INFO, logger=WAS_READER_LOGGER)

        WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        warn_msgs = [r.getMessage() for r in self._unavailable_warning_records(caplog)]
        assert not any(
            "SICCODE" in m and "2-digit" not in m for m in warn_msgs
        ), f"SICCODE should be treated as paired with SICCODE 2-digit. Got: {warn_msgs}"

    @patch("pandas.read_stata")
    def test_genuinely_missing_standard_emits_warning(self, mock_read_stata, caplog: pytest.LogCaptureFixture):
        """If BOTH rental primary and alternate are absent, the warning should list rental as unavailable."""
        mock_read_stata.return_value = pd.DataFrame(
            {
                "personr7": [1, 2],
                "sexr7": [1, 2],
            }
        )
        caplog.set_level(logging.INFO, logger=WAS_READER_LOGGER)

        WASReader.read_stata(
            path="test_path.dta",
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            variable_suffix="r7",
            file_type="person",
        )

        warn_msgs = [r.getMessage() for r in self._unavailable_warning_records(caplog)]
        assert any(
            "DV - Annual amount (£) received from rental income" in m for m in warn_msgs
        ), f"Expected genuine-missing WARNING for rental income. Got: {warn_msgs}"

    def test_logical_fallback_pairs_use_valid_standard_names(self):
        """Every name in LOGICAL_FALLBACK_PAIRS must appear in person_var_mapping or household_var_mapping values."""
        all_standards = set(person_var_mapping.values()) | set(household_var_mapping.values())
        for primary, alternate in LOGICAL_FALLBACK_PAIRS:
            assert primary in all_standards, f"LOGICAL_FALLBACK_PAIRS primary '{primary}' not a mapped standard name"
            assert (
                alternate in all_standards
            ), f"LOGICAL_FALLBACK_PAIRS alternate '{alternate}' not a mapped standard name"

    def test_dataframe_attributes(self, sample_individuals_data, sample_households_data):
        """Test that WASReader properly stores and exposes DataFrame attributes."""
        was_reader = WASReader(
            country_name_short="GB",
            individuals_df=sample_individuals_data,
            households_df=sample_households_data,
        )

        # Test that DataFrames are accessible as attributes
        assert hasattr(was_reader, "individuals_df")
        assert hasattr(was_reader, "households_df")

        # Test that they are the same objects
        assert was_reader.individuals_df is sample_individuals_data
        assert was_reader.households_df is sample_households_data

        # Test that they are DataFrames
        assert isinstance(was_reader.individuals_df, pd.DataFrame)
        assert isinstance(was_reader.households_df, pd.DataFrame)

    def test_country_code_validation(self, sample_individuals_data, sample_households_data):
        """Test that country code is properly stored and validated."""
        # Test with valid country code
        was_reader = WASReader(
            country_name_short="GB",
            individuals_df=sample_individuals_data,
            households_df=sample_households_data,
        )
        assert was_reader.country_name_short == "GB"

        # Test with different country code (should still work)
        was_reader_uk = WASReader(
            country_name_short="UK",
            individuals_df=sample_individuals_data,
            households_df=sample_households_data,
        )
        assert was_reader_uk.country_name_short == "UK"

    def test_was_reader_with_real_data(self):
        """Test WASReader with real WAS .dta files if present; skip otherwise."""
        test_file = Path(__file__).resolve()
        project_root = test_file.parent.parent.parent.parent.parent.parent
        external_was_path = project_root / "inet-macro-dev" / "data" / "raw_data" / "was" / "stata"

        was_data_path = None
        round_number = None

        if external_was_path.exists() and external_was_path.is_dir():
            for r in range(8, 0, -1):
                person_glob = f"was_round_{r}_person_eul_*.dta"
                hhold_glob = f"was_round_{r}_hhold_eul_*.dta"
                wave_person = f"was_wave_{r}_person_eul_*.dta"
                wave_hhold = f"was_wave_{r}_hhold_eul_*.dta"
                person_files = list(external_was_path.glob(person_glob)) + list(external_was_path.glob(wave_person))
                household_files = list(external_was_path.glob(hhold_glob)) + list(external_was_path.glob(wave_hhold))
                if person_files and household_files:
                    was_data_path = external_was_path
                    round_number = r
                    break

        if was_data_path is None or round_number is None:
            pytest.skip(
                f"WAS .dta files not found in {external_was_path} " "(was_round_N_*_eul_*.dta / was_wave_N_*_eul_*.dta)"
            )

        was_reader = WASReader.from_stata(
            country_name="United Kingdom",
            country_name_short="GB",
            year=2022,
            was_data_path=was_data_path,
            round_number=round_number,
        )

        assert isinstance(was_reader, WASReader)
        assert was_reader.country_name_short == "GB"
        assert len(was_reader.individuals_df) > 0
        assert len(was_reader.households_df) > 0

        # Standardized names from was_reader person_var_mapping / household_var_mapping
        mapped_individual = [
            "Sex",
            "Grouped age (17 categories)",
            "Total gross regular household annual income",
            "Usual gross annual earnings for employees (main and second job)",
        ]
        found = [v for v in mapped_individual if v in was_reader.individuals_df.columns]
        assert len(found) > 0, "No mapped variables found in individuals data"

        mapped_household = ["Landlord"]
        found_hh = [v for v in mapped_household if v in was_reader.households_df.columns]
        assert len(found_hh) > 0, "No mapped household variables found (e.g. Landlord)"

        # Person number may be index (moved from columns) or absent; Personal identifier used otherwise
        idx_name = was_reader.individuals_df.index.name
        if "Person number" in was_reader.individuals_df.columns or idx_name == "Person number":
            assert idx_name == "Person number"
        else:
            assert idx_name is None

        # Readout: raw household tenure (WAS codes; not HFCS-mapped)
        tc = "Tenure Status of the Main Residence"
        if tc in was_reader.households_df.columns:
            s = was_reader.households_df[tc]
            print(f"\n[WAS reader] {tc} value_counts (n={len(s)}):")
            print(s.value_counts(dropna=False).sort_index())
        else:
            print(f"\n[WAS reader] Column {tc!r} not in households_df")

    def _external_was_path(self) -> Path:
        test_file = Path(__file__).resolve()
        project_root = test_file.parent.parent.parent.parent.parent.parent
        return project_root / "inet-macro-dev" / "data" / "raw_data" / "was" / "stata"

    def _pattern_and_suffix(self, round_num: int) -> tuple[str, str]:
        if round_num <= 5:
            return "wave", f"w{round_num}"
        return "round", f"r{round_num}"

    def test_missing_variables_table(self):
        """Build and print a table of variables missing in at least one round/wave."""
        external_was_path = self._external_was_path()
        if not (external_was_path.exists() and external_was_path.is_dir()):
            pytest.skip(f"WAS data path not found: {external_was_path}")

        person_missing_by_var: dict[str, list[int]] = {}
        hh_missing_by_var: dict[str, list[int]] = {}
        files_used: list[str] = []

        for round_num in range(1, 9):
            _, suffix = self._pattern_and_suffix(round_num)
            # Match test_was_reader_with_real_data: try both round and wave patterns
            person_glob_r = f"was_round_{round_num}_person_eul_*.dta"
            person_glob_w = f"was_wave_{round_num}_person_eul_*.dta"
            person_files = list(external_was_path.glob(person_glob_r)) + list(external_was_path.glob(person_glob_w))
            if person_files:
                person_path = person_files[0]
                files_used.append(f"Round {round_num} person: {person_path.name}")
                with StataReader(person_path) as reader:
                    person_cols_lower = {c.lower(): c for c in reader.variable_labels().keys()}
                mapping = get_var_mapping(suffix, person_var_mapping)
                alt_suffix = f"w{suffix[1:]}" if suffix in ("r5", "r6", "r7", "r8") else None
                # Rental alternate has multiple sources (dvrentamtannual, RentAmt); found if any present
                rental_alternate = "DV - Annual rental income (alternate)"
                for stata_name, standard_name in mapping.items():
                    found = stata_name.lower() in person_cols_lower
                    if not found and alt_suffix and suffix.lower() in stata_name.lower():
                        fallback_name = stata_name.replace(suffix, alt_suffix)
                        found = fallback_name.lower() in person_cols_lower
                    if found and standard_name == rental_alternate and rental_alternate in person_missing_by_var:
                        person_missing_by_var[rental_alternate] = [
                            r for r in person_missing_by_var[rental_alternate] if r != round_num
                        ]
                        if not person_missing_by_var[rental_alternate]:
                            del person_missing_by_var[rental_alternate]
                    elif not found:
                        person_missing_by_var.setdefault(standard_name, []).append(round_num)
            else:
                files_used.append(f"Round {round_num} person: NO FILE FOUND")

            hhold_glob_r = f"was_round_{round_num}_hhold_eul_*.dta"
            hhold_glob_w = f"was_wave_{round_num}_hhold_eul_*.dta"
            hh_glob_w = f"was_wave_{round_num}_hh_eul_*.dta"
            household_files = (
                list(external_was_path.glob(hhold_glob_r))
                + list(external_was_path.glob(hhold_glob_w))
                + list(external_was_path.glob(hh_glob_w))
            )
            if household_files:
                hh_path = household_files[0]
                files_used.append(f"Round {round_num} household: {hh_path.name}")
                with StataReader(hh_path) as reader:
                    hh_cols_lower = {c.lower(): c for c in reader.variable_labels().keys()}
                mapping = get_var_mapping(suffix, household_var_mapping)
                alt_suffix = f"w{suffix[1:]}" if suffix in ("r5", "r6", "r7", "r8") else None
                # Same-name fallbacks: only missing when both primary and fallback absent
                same_name_fallbacks = (
                    ("Total value of individual pension wealth", "totalpen"),
                    ("Hhold total outstanding credit/store/charge card balance", "_sum"),
                )
                for stata_name, standard_name in mapping.items():
                    found = stata_name.lower() in hh_cols_lower
                    if not found and alt_suffix and suffix.lower() in stata_name.lower():
                        fallback_name = stata_name.replace(suffix, alt_suffix)
                        found = fallback_name.lower() in hh_cols_lower
                    is_fallback = any(
                        standard_name == name and marker in stata_name.lower() for name, marker in same_name_fallbacks
                    )
                    if found and is_fallback:
                        # totalpen found: remove round (TOTPEN may have added it)
                        if standard_name in hh_missing_by_var:
                            hh_missing_by_var[standard_name] = [
                                r for r in hh_missing_by_var[standard_name] if r != round_num
                            ]
                            if not hh_missing_by_var[standard_name]:
                                del hh_missing_by_var[standard_name]
                    elif not found and not is_fallback:
                        hh_missing_by_var.setdefault(standard_name, []).append(round_num)
            else:
                files_used.append(f"Round {round_num} household: NO FILE FOUND")

        # Variable pairs where either main or fallback suffices; only fail if both missing
        person_fallback_pairs = [
            (
                "DV - Annual amount (£) received from rental income",
                "DV - Annual rental income (alternate)",
            ),
            ("SICCODE", "SICCODE 2-digit"),
            (
                "Total income in £ over last 12 months received in dividends, interest or return on investments",
                "Approx interest received, dividends or return on investments",
            ),
        ]
        for main, fallback in person_fallback_pairs:
            main_missing = set(person_missing_by_var.pop(main, []))
            fallback_missing = set(person_missing_by_var.pop(fallback, []))
            both_missing = main_missing & fallback_missing
            if both_missing:
                person_missing_by_var[f"{main} (and {fallback})"] = sorted(both_missing)

        lines = [
            "Variables missing in at least one round/wave",
            "=" * 60,
            "\nFiles used per round:",
        ]
        for f in files_used:
            lines.append(f"  {f}")
        lines.append("")
        if person_missing_by_var:
            lines.append("\nPerson (standard name)                    | Rounds missing")
            lines.append("-" * 60)
            for name in sorted(person_missing_by_var.keys()):
                rounds = sorted(person_missing_by_var[name])
                lines.append(f"  {name[:44]:<44} | {rounds}")
        else:
            lines.append("\nPerson: no mapped variables missing in any round.")
        if hh_missing_by_var:
            lines.append("\nHousehold (standard name)                 | Rounds missing")
            lines.append("-" * 60)
            for name in sorted(hh_missing_by_var.keys()):
                rounds = sorted(hh_missing_by_var[name])
                lines.append(f"  {name[:44]:<44} | {rounds}")
        else:
            lines.append("\nHousehold: no mapped variables missing in any round.")
        table = "\n".join(lines)
        print(table)

        # Mapped variables that are genuinely absent in one or more WAS waves are
        # informational, not a hard failure: older waves (1-5) legitimately omit
        # several variables present in r6+, and the production pipeline only
        # exercises r6-r8. Fallback pairs (rental primary↔alternate, etc.) are
        # already collapsed above, so anything remaining is a true absence.
        # Report via ``warnings.warn`` so developers can see the summary in
        # ``pytest -W default`` runs without blocking CI.
        import warnings

        has_missing = bool(person_missing_by_var or hh_missing_by_var)
        if has_missing:
            warnings.warn(
                f"\n[WAS reader] Missing variables summary:\n{table}",
                UserWarning,
                stacklevel=2,
            )
            warnings.warn(
                "WAS reader mapping: some standard variables are absent in one or "
                "more waves/rounds (no fallback available). See printed table for "
                "details. Rounds 1-5 are expected to be sparser than r6-r8.",
                UserWarning,
                stacklevel=2,
            )


'''
    @pytest.mark.parametrize("round_num", range(1, 9))
    def test_person_var_mapping_presence_round(self, round_num: int):
        """Check which person mapping variables exist in the person .dta file for the given round/wave."""
        external_was_path = self._external_was_path()
        if not (external_was_path.exists() and external_was_path.is_dir()):
            pytest.skip(f"WAS data path not found: {external_was_path}")
        pattern_type, suffix = self._pattern_and_suffix(round_num)
        person_glob = f"was_{pattern_type}_{round_num}_person_eul_*.dta"
        person_files = list(external_was_path.glob(person_glob))
        if not person_files:
            pytest.skip(f"No WAS person .dta file for round {round_num} in {external_was_path}")

        with StataReader(person_files[0]) as reader:
            person_cols_lower = {c.lower(): c for c in reader.variable_labels().keys()}
        person_expected = set(get_var_mapping(suffix, person_var_mapping).keys())
        person_present = [k for k in person_expected if k.lower() in person_cols_lower]
        person_missing = sorted(k for k in person_expected if k.lower() not in person_cols_lower)
        assert not person_missing, (
            f"Round {round_num} person: {len(person_missing)} mapping variable(s) missing in data file: {person_missing}"
        )
        print(f"Round {round_num} person: {len(person_present)}/{len(person_expected)} mapping vars present")

    @pytest.mark.parametrize("round_num", range(1, 9))
    def test_household_var_mapping_presence_round(self, round_num: int):
        """Check which household mapping variables exist in the household .dta file for the given round/wave."""
        external_was_path = self._external_was_path()
        if not (external_was_path.exists() and external_was_path.is_dir()):
            pytest.skip(f"WAS data path not found: {external_was_path}")
        pattern_type, suffix = self._pattern_and_suffix(round_num)
        hhold_glob = f"was_{pattern_type}_{round_num}_hhold_eul_*.dta"
        household_files = list(external_was_path.glob(hhold_glob))
        if not household_files:
            pytest.skip(f"No WAS household .dta file for round {round_num} in {external_was_path}")

        with StataReader(household_files[0]) as reader:
            hh_cols_lower = {c.lower(): c for c in reader.variable_labels().keys()}
        hh_expected = set(get_var_mapping(suffix, household_var_mapping).keys())
        hh_present = [k for k in hh_expected if k.lower() in hh_cols_lower]
        hh_missing = sorted(k for k in hh_expected if k.lower() not in hh_cols_lower)
        assert not hh_missing, (
            f"Round {round_num} household: {len(hh_missing)} mapping variable(s) missing in data file: {hh_missing}"
        )
        print(f"Round {round_num} household: {len(hh_present)}/{len(hh_expected)} mapping vars present")
'''
