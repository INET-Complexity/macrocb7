import pandas as pd


def count_quarters(y_inference_start, y_inference_end):
    # Start is Q1 of the year, and end is Q4 of the year. The number of quarters is the difference in years multiplied by 4, plus the difference in quarters.
    return (y_inference_end - y_inference_start + 1) * 4