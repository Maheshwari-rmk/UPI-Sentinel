

import pandas as pd


def calculate_customer_profiles(df):

    df = df.sort_values("step", kind="stable").copy()
    df = df.reset_index(drop=True)

    # Previous transaction count
    grouped = df.groupby("nameOrig", sort=False)

    df["previous_transactions"] = grouped.cumcount()

    # Previous cumulative amount / previous transaction count
    cumulative_amount = grouped["amount"].cumsum() - df["amount"]

    df["previous_avg_amount"] = (
        cumulative_amount /
        df["previous_transactions"].replace(0, float("nan"))
    )

    # Amount deviation
    df["amount_deviation"] = (
        df["amount"] /
        df["previous_avg_amount"].replace(0, float("nan"))
    ).fillna(0)

    # Transactions in each hour
    df["transactions_this_hour"] = (
        df.groupby(["nameOrig", "step"], sort=False)["amount"]
        .transform("size")
    )

    # Historical hourly average
    hourly = (
        df[["nameOrig", "step", "transactions_this_hour"]]
        .drop_duplicates(["nameOrig", "step"])
        .copy()
    )

    hourly["previous_hourly_avg"] = (
        hourly.groupby("nameOrig", sort=False)["transactions_this_hour"]
        .transform(
            lambda x: (
                x.shift(1).expanding().mean()
            )
        )
    )

    df = df.merge(
        hourly[["nameOrig", "step", "previous_hourly_avg"]],
        on=["nameOrig", "step"],
        how="left",
        sort=False
    )

    df["frequency_deviation"] = (
        df["transactions_this_hour"] /
        df["previous_hourly_avg"].replace(0, float("nan"))
    ).fillna(0)

    return df
