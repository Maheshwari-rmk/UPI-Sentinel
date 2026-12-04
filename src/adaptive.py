
import pandas as pd


def calculate_adaptive_risk(df):
    """
    Adjust risk sensitivity based on how much customer history is available.
    """

    df = df.copy()

    # Measure available customer history
    df["history_confidence"] = (
        df["previous_transactions"] / 10
    ).clip(upper=1)

    # Calculate the general average transaction amount
    global_avg_amount = df["amount"].mean()

    # Replace missing personal averages with the general average
    personal_avg = df["previous_avg_amount"].fillna(
        global_avg_amount
    )

    # Combine personal history with the general baseline
    df["adaptive_reference_amount"] = (
        df["history_confidence"] * personal_avg
        + (1 - df["history_confidence"]) * global_avg_amount
    )
        # Measure how unusual the current transaction amount is
    df["adaptive_amount_deviation"] = (
        df["amount"] /
        df["adaptive_reference_amount"].replace(0, float("nan"))
    ).fillna(0)

    return df
