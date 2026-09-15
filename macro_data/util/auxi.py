def add_n_quarters_to_year(year: int, n_quarters: int) -> int:
    # Year always starts at Q1
    # Return the year after adding n_quarters as int
    total_quarters = (year * 4) + n_quarters
    new_year = total_quarters // 4
    new_quarter = total_quarters % 4
    if new_quarter == 0:
        new_year -= 1
    return new_year


def subtract_n_quarters_from_year(year: int, n_quarters: int) -> int:
    # Year always starts at Q1
    # Return the year after subtracting n_quarters as int
    total_quarters = (year * 4) - n_quarters
    new_year = total_quarters // 4
    new_quarter = total_quarters % 4
    if new_quarter == 0:
        new_year -= 1
    return new_year



def add_n_quarters_to_quarter(n_quarters: int) -> int:
    # end_quarter the Q1 (0) + n_quarters
    quarter = (n_quarters - 1) % 4
    return quarter