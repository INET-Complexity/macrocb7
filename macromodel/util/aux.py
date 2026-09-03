import pandas as pd


def count_quarters(y_inference_start, y_inference_end):
    start = pd.Timestamp(y_inference_start)
    end = pd.Timestamp(y_inference_end)
    return (end - start).days // 90 + 1